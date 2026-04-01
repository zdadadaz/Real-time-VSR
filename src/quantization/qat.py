"""
Quantization-Aware Training (QAT)
==================================
Replaces PTQ for ASIC deployment. Inserts differentiable fake-quantization
nodes during training so the model learns to be robust to INT8 rounding.

Components:
  FakeQuantize     — STE quantization node (differentiable, learned scale)
  QATConv2d        — Conv2d with per-channel weight + per-tensor activation FQ
  QuantizedLCSA    — LCSA wrapper: quantizes projections, keeps top-K in FP32
  prepare_qat(model)     — in-place model transformation to QAT mode
  convert_to_int8(model) — fold scales into weights, remove FakeQuantize nodes
  export_scales(model, path) — write scale YAML for ASIC team

ASIC constraints:
  - All Conv2d and Linear weights: per-channel INT8 (signed, [-128, 127])
  - All activations: per-tensor INT8 (signed)
  - Top-K selection in LCSA: must stay FP32 (argmax is non-differentiable)
  - Scale factors: learned parameters exported as static values after training
"""

import copy
from pathlib import Path
from typing import Dict

import torch
import torch.nn as nn
import torch.nn.functional as F
import yaml


# ─────────────────────────────────────────────────────────────────────────────
# Straight-Through Estimator quantization
# ─────────────────────────────────────────────────────────────────────────────

class _STEQuantize(torch.autograd.Function):
    """
    Straight-Through Estimator for INT8 quantization.
    Forward:  round(clamp(x / scale, qmin, qmax)) * scale
    Backward: identity (gradient passes through unchanged)
    """
    @staticmethod
    def forward(ctx, x: torch.Tensor, scale: torch.Tensor,
                qmin: int, qmax: int) -> torch.Tensor:
        x_q = torch.round(x / scale).clamp(qmin, qmax)
        return x_q * scale

    @staticmethod
    def backward(ctx, grad_output):
        return grad_output, None, None, None


class FakeQuantize(nn.Module):
    """
    Differentiable quantization node with a learnable scale parameter.

    Args:
        num_bits:    Bit-width (default 8)
        per_channel: If True, scale has shape (num_channels,); else scalar
        num_channels: Number of channels (only used when per_channel=True)
        symmetric:   Symmetric quantization (default True, suited for ASIC)
    """
    def __init__(self,
                 num_bits: int = 8,
                 per_channel: bool = False,
                 num_channels: int = 1,
                 symmetric: bool = True):
        super().__init__()
        self.num_bits  = num_bits
        self.symmetric = symmetric
        self.qmin = -(2 ** (num_bits - 1))
        self.qmax =  (2 ** (num_bits - 1)) - 1

        # Learnable log-scale (log ensures scale stays positive)
        if per_channel:
            self.log_scale = nn.Parameter(torch.zeros(num_channels))
        else:
            self.log_scale = nn.Parameter(torch.zeros(1))

        self.per_channel = per_channel
        self.num_channels = num_channels

    @property
    def scale(self) -> torch.Tensor:
        return self.log_scale.exp().clamp(min=1e-8)

    def _broadcast_scale(self, x: torch.Tensor) -> torch.Tensor:
        """Reshape scale to broadcast against input x."""
        if not self.per_channel or x.dim() == 1:
            return self.scale
        shape = [1] * x.dim()
        shape[0] = -1  # output channel axis
        return self.scale.view(shape)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        s = self._broadcast_scale(x)
        return _STEQuantize.apply(x, s, self.qmin, self.qmax)

    def initialize_scale(self, x: torch.Tensor):
        """Initialize scale from tensor statistics (absmax per channel or global)."""
        with torch.no_grad():
            if self.per_channel and x.dim() >= 2:
                # Per-output-channel absmax
                max_val = x.abs().amax(dim=list(range(1, x.dim()))) / self.qmax
                self.log_scale.copy_(max_val.clamp(min=1e-8).log())
            else:
                max_val = x.abs().max() / self.qmax
                self.log_scale.fill_(max_val.clamp(min=1e-8).log())

    def extra_repr(self) -> str:
        return (f"bits={self.num_bits}, per_channel={self.per_channel}, "
                f"scale≈{self.scale.mean().item():.4f}")


# ─────────────────────────────────────────────────────────────────────────────
# QAT-wrapped Conv2d
# ─────────────────────────────────────────────────────────────────────────────

class QATConv2d(nn.Module):
    """
    Drop-in replacement for nn.Conv2d in QAT mode.
    Wraps the original conv and inserts FakeQuantize on weights and activations.

    Weight quantization:  per-channel (per output channel) — more accurate
    Activation quantization: per-tensor — simpler for ASIC datapath
    """
    def __init__(self, conv: nn.Conv2d):
        super().__init__()
        self.in_channels  = conv.in_channels
        self.out_channels = conv.out_channels
        self.kernel_size  = conv.kernel_size
        self.stride       = conv.stride
        self.padding      = conv.padding
        self.dilation     = conv.dilation
        self.groups       = conv.groups

        # Copy weight and bias as parameters (keeps them trainable)
        self.weight = nn.Parameter(conv.weight.clone())
        self.bias   = nn.Parameter(conv.bias.clone()) if conv.bias is not None else None

        # Per-channel weight quantizer
        self.weight_fq = FakeQuantize(num_bits=8, per_channel=True,
                                       num_channels=self.out_channels)
        self.weight_fq.initialize_scale(self.weight.data)

        # Per-tensor activation quantizer
        self.act_fq = FakeQuantize(num_bits=8, per_channel=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Quantize activations
        x_q = self.act_fq(x)
        # Quantize weights
        w_q = self.weight_fq(self.weight)
        return F.conv2d(x_q, w_q, self.bias,
                        self.stride, self.padding, self.dilation, self.groups)

    def extra_repr(self) -> str:
        return (f"{self.in_channels}, {self.out_channels}, "
                f"kernel={self.kernel_size}, stride={self.stride}")


# ─────────────────────────────────────────────────────────────────────────────
# LCSA-specific quantization wrapper
# ─────────────────────────────────────────────────────────────────────────────

class QuantizedLCSA(nn.Module):
    """
    Wraps an LCSAEncoderBlock to quantize QKV and output projections
    while keeping the sparse top-K score computation in FP32.

    The top-K selection (torch.topk) is non-differentiable and must stay FP32.
    Only the linear projections before/after attention are quantized.
    """
    def __init__(self, lcsa_block: nn.Module):
        super().__init__()
        self.block = lcsa_block
        # Quantize the QKV and output projections within the attention module
        attn = getattr(lcsa_block, 'attn', None)
        if attn is not None:
            for proj_name in ('qkv', 'proj'):
                proj = getattr(attn, proj_name, None)
                if isinstance(proj, nn.Linear):
                    qat_proj = QATLinear(proj)
                    setattr(attn, proj_name, qat_proj)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class QATLinear(nn.Module):
    """QAT-wrapped Linear layer (used for LCSA attention projections)."""
    def __init__(self, linear: nn.Linear):
        super().__init__()
        self.in_features  = linear.in_features
        self.out_features = linear.out_features
        self.weight = nn.Parameter(linear.weight.clone())
        self.bias   = nn.Parameter(linear.bias.clone()) if linear.bias is not None else None

        self.weight_fq = FakeQuantize(num_bits=8, per_channel=True,
                                       num_channels=self.out_features)
        self.weight_fq.initialize_scale(self.weight.data)
        self.act_fq = FakeQuantize(num_bits=8, per_channel=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.linear(self.act_fq(x), self.weight_fq(self.weight), self.bias)


def _quantize_linear(linear: nn.Linear) -> QATLinear:
    return QATLinear(linear)


# ─────────────────────────────────────────────────────────────────────────────
# Model transformation: FP32 → QAT
# ─────────────────────────────────────────────────────────────────────────────

def prepare_qat(model: nn.Module) -> nn.Module:
    """
    In-place transformation: replace Conv2d → QATConv2d, Linear → QATLinear,
    and LCSA blocks → QuantizedLCSA throughout the model.

    Call this at qat_start_epoch in the training loop.
    """
    # Replace LCSA blocks (import here to avoid circular deps)
    try:
        from attention.lcsa import LCSAEncoderBlock
        _replace_lcsa(model, LCSAEncoderBlock)
    except ImportError:
        pass  # LCSA not available in this path

    # Replace Conv2d and Linear layers (that are not already part of QuantizedLCSA)
    _replace_layers(model)

    print(f"[QAT] Model converted to QAT mode.")
    n_fq = sum(1 for m in model.modules() if isinstance(m, FakeQuantize))
    print(f"[QAT] FakeQuantize nodes inserted: {n_fq}")
    return model


def _replace_layers(model: nn.Module, prefix: str = ''):
    """Recursively replace nn.Conv2d and nn.Linear with QAT versions."""
    for name, module in list(model.named_children()):
        full_name = f"{prefix}.{name}" if prefix else name
        
        # Skip if it's already a QAT module
        if isinstance(module, (QATConv2d, QATLinear, FakeQuantize, QuantizedLCSA)):
            continue

        if isinstance(module, nn.Conv2d):
            qat_conv = QATConv2d(module)
            setattr(model, name, qat_conv)
        elif isinstance(module, nn.Linear):
            qat_lin = QATLinear(module)
            setattr(model, name, qat_lin)
        else:
            _replace_layers(module, full_name)


def _replace_lcsa(model: nn.Module, LCSAEncoderBlock, prefix: str = ''):
    """Recursively replace LCSAEncoderBlock with QuantizedLCSA."""
    for name, module in list(model.named_children()):
        if isinstance(module, LCSAEncoderBlock):
            setattr(model, name, QuantizedLCSA(module))
        elif not isinstance(module, (QuantizedLCSA, QATConv2d, QATLinear, FakeQuantize)):
            _replace_lcsa(module, LCSAEncoderBlock,
                          f"{prefix}.{name}" if prefix else name)



# ─────────────────────────────────────────────────────────────────────────────
# Model export: QAT → static INT8
# ─────────────────────────────────────────────────────────────────────────────

def convert_to_int8(model: nn.Module) -> nn.Module:
    """
    In-place: fold learned FakeQuantize scales into integer weights and
    replace QATConv2d / QATLinear with standard INT8 Conv2d / Linear.

    The resulting model has no FakeQuantize nodes and stores weights as
    float32 pre-scaled values (for compatibility with PyTorch inference).
    ASIC team uses export_scales() for the actual fixed-point implementation.
    """
    for name, module in list(model.named_children()):
        if isinstance(module, QATConv2d):
            # Fold: store the quantized weight as float (scaled integers)
            with torch.no_grad():
                w_q = module.weight_fq(module.weight)
            conv = nn.Conv2d(
                module.in_channels, module.out_channels, module.kernel_size,
                stride=module.stride, padding=module.padding,
                dilation=module.dilation, groups=module.groups,
                bias=module.bias is not None,
            )
            conv.weight = nn.Parameter(w_q)
            if module.bias is not None:
                conv.bias = module.bias
            setattr(model, name, conv)
        elif isinstance(module, QATLinear):
            with torch.no_grad():
                w_q = module.weight_fq(module.weight)
            lin = nn.Linear(module.in_features, module.out_features,
                            bias=module.bias is not None)
            lin.weight = nn.Parameter(w_q)
            if module.bias is not None:
                lin.bias = module.bias
            setattr(model, name, lin)
        elif isinstance(module, QuantizedLCSA):
            # Unwrap and convert inner block
            inner = module.block
            convert_to_int8(inner)
            setattr(model, name, inner)
        else:
            convert_to_int8(module)
    return model


# ─────────────────────────────────────────────────────────────────────────────
# Scale export for ASIC team
# ─────────────────────────────────────────────────────────────────────────────

def export_scales(model: nn.Module, path) -> Dict[str, dict]:
    """
    Export all learned scale factors as a YAML file for the ASIC team.
    Each entry specifies the per-channel weight scales and activation scale
    for a quantized layer.

    Args:
        model: QAT model (must have QATConv2d / QATLinear modules)
        path:  Output path for the YAML file

    Returns:
        dict mapping layer name → {'weight_scales': [...], 'act_scale': float}
    """
    scales: Dict[str, dict] = {}
    for full_name, module in model.named_modules():
        if isinstance(module, QATConv2d):
            scales[full_name] = {
                'type': 'Conv2d',
                'weight_scales': module.weight_fq.scale.detach().cpu().tolist(),
                'act_scale': float(module.act_fq.scale.detach().cpu().item()),
            }
        elif isinstance(module, QATLinear):
            scales[full_name] = {
                'type': 'Linear',
                'weight_scales': module.weight_fq.scale.detach().cpu().tolist(),
                'act_scale': float(module.act_fq.scale.detach().cpu().item()),
            }

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, 'w') as f:
        yaml.dump({'int8_scales': scales, 'num_bits': 8}, f, default_flow_style=False)

    print(f"[QAT] Exported {len(scales)} layer scales → {path}")
    return scales
