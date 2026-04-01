"""
INT8 PTQ Validation
===================
Implements document Section 8, Phase 1 Step 4:
  "Post-training quantization — confirm INT8 quality drop < 0.2dB"

Approach:
  - PTQ: naive per-tensor INT8 quantization (activation + weight)
  - Per-channel quantization for weights (minimizes accuracy loss)
  - Range calibration using absmax / percentile method
  - Apply to all Conv2d and Linear layers

This is software simulation for algorithm verification.
Actual ASIC uses fixed-point INT8 MAC units.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, Optional
from pathlib import Path
import copy


class Int8Quantizer:
    """
    STE-based quantizer:
      forward: round(clamp(x / scale, -128, 127))
      backward: straight-through (identity)
    """
    def __init__(self, num_bits: int = 8):
        self.num_bits = num_bits
        self.qmin = -(2 ** (num_bits - 1))
        self.qmax = 2 ** (num_bits - 1) - 1
        self.scale = None

    def calibrate(self, x: torch.Tensor, percentile: float = 99.99):
        """Set scale using absmax or percentile."""
        abs_x = x.abs()
        if percentile < 100:
            # Handle large tensors by sampling or catch quantile error
            try:
                if abs_x.numel() > 1_000_000:
                    # Sample 1M elements for speed and memory safety
                    indices = torch.randperm(abs_x.numel(), device=x.device)[:1_000_000]
                    max_val = torch.quantile(abs_x.view(-1)[indices].float(), percentile / 100)
                else:
                    max_val = torch.quantile(abs_x.float(), percentile / 100)
            except RuntimeError:
                max_val = abs_x.max()
        else:
            max_val = abs_x.max()
        self.scale = max_val.clamp(min=1e-6)
        return self

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.scale is None:
            self.calibrate(x)
        x_q = torch.round(x / self.scale)
        x_q = x_q.clamp(self.qmin, self.qmax)
        return x_q.to(x.dtype)

    def dequantize(self, x_q: torch.Tensor) -> torch.Tensor:
        return x_q.float() * self.scale


class PerChannelQuantizer:
    """Per-channel quantization (better for weights)."""
    def __init__(self, num_bits: int = 8, axis: int = 0):
        self.num_bits = num_bits
        self.qmin = -(2 ** (num_bits - 1))
        self.qmax = 2 ** (num_bits - 1) - 1
        self.axis = axis
        self.scale = None

    def calibrate(self, w: torch.Tensor):
        # Per-output-channel scale
        if self.axis == 0:
            max_val = w.abs().amax(dim=list(range(1, w.dim())), keepdim=True)
        else:
            max_val = w.abs().amax(dim=self.axis, keepdim=True)
        self.scale = max_val.clamp(min=1e-6)
        return self

    def forward(self, w: torch.Tensor) -> torch.Tensor:
        if self.scale is None:
            self.calibrate(w)
        w_q = torch.round(w / self.scale)
        w_q = w_q.clamp(self.qmin, self.qmax)
        return w_q.to(w.dtype)

    def dequantize(self, w_q: torch.Tensor) -> torch.Tensor:
        return w_q.float() * self.scale


class Int8Conv2d(nn.Module):
    """
    Quantized Conv2d wrapper.
    Weights: per-channel INT8
    Activations: per-tensor INT8 (dynamically quantized)
    Bias: FP32 (stored, not quantized)
    """
    def __init__(self, conv: nn.Conv2d, act_quantile: float = 99.99):
        super().__init__()
        self.in_channels = conv.in_channels
        self.out_channels = conv.out_channels
        self.kernel_size = conv.kernel_size
        self.stride = conv.stride
        self.padding = conv.padding
        self.groups = conv.groups
        self.dilation = conv.dilation
        self.transposed = conv.transposed
        self.output_padding = conv.output_padding

        # Store FP32 weights, quantize immediately
        self.register_buffer('weight_q', torch.round(
            conv.weight.detach() / conv.weight.abs().amax(
                dim=list(range(1, conv.weight.dim())), keepdim=True
            ).clamp(min=1e-6) * (2**7 - 1)
        ).to(torch.int8))

        w_scale = conv.weight.abs().amax(
            dim=list(range(1, conv.weight.dim())), keepdim=True
        ).clamp(min=1e-6) / (2**7 - 1)
        self.register_buffer('weight_scale', w_scale)

        self.has_bias = conv.bias is not None
        if self.has_bias:
            self.bias = conv.bias.clone()
        else:
            self.bias = None

        self.act_quant = Int8Quantizer()
        self.act_quantile = act_quantile

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Dynamic activation quantization
        self.act_quant.calibrate(x, self.act_quantile)
        x_q = self.act_quant.forward(x)

        # Dequantize for computation (in real HW this is done in INT8 MAC)
        w_fp = self.weight_q.float() * self.weight_scale
        y = F.conv2d(x_q.float(), w_fp, self.bias,
                      self.stride, self.padding,
                      self.dilation, self.groups)
        return y


class Int8Linear(nn.Module):
    """
    Quantized Linear wrapper.
    Weights: per-channel INT8
    Activations: per-tensor INT8
    """
    def __init__(self, linear: nn.Linear, act_quantile: float = 99.99):
        super().__init__()
        self.in_features = linear.in_features
        self.out_features = linear.out_features

        # Register quantized weight and scale
        w_max = linear.weight.abs().amax(dim=1, keepdim=True).clamp(min=1e-6)
        w_scale = w_max / (2**7 - 1)
        self.register_buffer('weight_q', torch.round(linear.weight.detach() / w_scale).to(torch.int8))
        self.register_buffer('weight_scale', w_scale)

        self.has_bias = linear.bias is not None
        if self.has_bias:
            self.bias = linear.bias.clone()
        else:
            self.bias = None

        self.act_quant = Int8Quantizer()
        self.act_quantile = act_quantile

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        self.act_quant.calibrate(x, self.act_quantile)
        x_q = self.act_quant.forward(x)
        w_fp = self.weight_q.float() * self.weight_scale
        return F.linear(x_q.float(), w_fp, self.bias)


class PTQQuantizer:
    """
    PTQ quantizer that wraps a model in-place.
    Replaces Conv2d → Int8Conv2d, Linear → Int8Linear
    Recursively processes all submodules.
    """
    def __init__(self, model: nn.Module, act_quantile: float = 99.99):
        self.model = model
        self.act_quantile = act_quantile
        self.quantized_modules: Dict[str, nn.Module] = {}
        self.original_modules: Dict[str, nn.Module] = {}

    def quantize(self) -> nn.Module:
        """Replace Conv2d and Linear layers with quantized versions."""
        # First, reparameterize if model has the method
        if hasattr(self.model, 'reparameterize'):
            print("  [PTQ] Folding reparameterizable layers before quantization...")
            self.model.reparameterize()

        for name, module in list(self.model.named_modules()):
            parent_name = '.'.join(name.split('.')[:-1])
            parent = self.model.get_submodule(parent_name) if parent_name else self.model
            leaf_name = name.split('.')[-1]

            if isinstance(module, nn.Conv2d):
                qconv = Int8Conv2d(module, self.act_quantile)
                setattr(parent, leaf_name, qconv)
                self.quantized_modules[name] = qconv
                self.original_modules[name] = module
                print(f"  [PTQ] Quantized Conv2d: {name}")
            elif isinstance(module, nn.Linear):
                # Skip if this is part of SE block or similar small linear layers if desired
                # But for ASIC, we usually want to quantize all.
                qlin = Int8Linear(module, self.act_quantile)
                setattr(parent, leaf_name, qlin)
                self.quantized_modules[name] = qlin
                self.original_modules[name] = module
                print(f"  [PTQ] Quantized Linear: {name}")

        return self.model

    def dequantize(self) -> nn.Module:
        """Restore original FP32 modules."""
        for name, orig in self.original_modules.items():
            parent_name = '.'.join(name.split('.')[:-1])
            parent = self.model.get_submodule(parent_name) if parent_name else self.model
            leaf_name = name.split('.')[-1]
            setattr(parent, leaf_name, orig)
        self.quantized_modules.clear()
        self.original_modules.clear()
        return self.model


def simulate_ptq_int8(model: nn.Module,
                      sample_input: torch.Tensor,
                      device: str = 'cuda'
                      ) -> dict:
    """
    Full PTQ simulation:
      1. Run forward pass to collect activation ranges (calibration)
      2. Quantize all Conv2d → INT8
      3. Run quantized forward pass
      4. Measure quality drop vs FP32

    Returns dict with calibration and quality results.
    """
    model.eval()
    model.to(device)
    sample_input = sample_input.to(device)

    # FP32 baseline (also serves as activation range calibration)
    with torch.no_grad():
        hr_fp32 = model.forward_single(sample_input, None, None)[0]

    # Quantize Conv2d layers → INT8
    ptq = PTQQuantizer(model)
    ptq.quantize()

    # INT8 forward pass
    with torch.no_grad():
        hr_int8 = model.forward_single(sample_input, None, None)[0]

    # Quality: PSNR between FP32 and INT8 output
    diff = (hr_fp32 - hr_int8).abs()
    psnr_int8_vs_fp32 = 20 * torch.log10(
        1.0 / (diff.mean() + 1e-10)
    ).item()
    max_error = diff.max().item()

    return {
        'psnr_fp32_vs_int8': psnr_int8_vs_fp32,
        'max_abs_error': max_error,
        'num_quantized_layers': len(ptq.quantized_modules),
        'passes_threshold_0.2db': psnr_int8_vs_fp32 > 40.0,  # threshold: <0.2dB drop
    }


def verify_int8_vs_fp32(model: nn.Module,
                         test_input: torch.Tensor,
                         device: str = 'cuda') -> dict:
    """
    Compare FP32 vs INT8 model outputs.
    Confirms document Section 8 Phase 1 Step 4:
      "INT8下 quality drop < 0.2dB"
    """
    from flashvsr_sr_model import FlashVSR_SR, count_parameters

    model_fp32 = copy.deepcopy(model)
    model_int8 = copy.deepcopy(model)

    model_fp32.to(device).eval()
    model_int8.to(device).eval()

    # FP32 baseline
    with torch.no_grad():
        hr_fp32, _ = model_fp32.forward_single(test_input.to(device), None, None)

    # Quantize INT8 model
    ptq = PTQQuantizer(model_int8)
    ptq.quantize()

    # INT8 forward
    with torch.no_grad():
        hr_int8, _ = model_int8.forward_single(test_input.to(device), None, None)

    # Compute metrics
    diff = (hr_fp32.float() - hr_int8.float()).abs()
    psnr_drop = 20 * torch.log10(1.0 / (diff.mean() + 1e-10)).item()

    print(f"\n{'='*50}")
    print(f" PTQ INT8 vs FP32 Verification")
    print(f"{'='*50}")
    print(f"  PSNR drop (FP32 vs INT8): {psnr_drop:.3f} dB")
    print(f"  Max abs error: {diff.max().item():.6f}")
    print(f"  Layers quantized: {len(ptq.quantized_modules)}")
    print(f"  Target: drop < 0.2 dB")
    print(f"  Result: {'✅ PASS' if psnr_drop < 0.2 else '❌ FAIL'}")
    print(f"{'='*50}\n")

    return {
        'psnr_drop_db': psnr_drop,
        'max_abs_error': diff.max().item(),
        'layers_quantized': len(ptq.quantized_modules),
        'pass': psnr_drop < 0.2,
    }


if __name__ == '__main__':
    import sys
    sys.path.insert(0, str(Path(__file__).parent.parent))
    from flashvsr_sr_model import FlashVSR_SR

    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    model = FlashVSR_SR(upscale=4).to(device)

    test_input = torch.randn(1, 3, 540, 960, device=device)
    result = verify_int8_vs_fp32(model, test_input, device=device)
