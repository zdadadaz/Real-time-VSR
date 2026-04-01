"""
FlashVSR-SR: Phase 1 Full Model Architecture
=============================================
Implements Section 6.2 of the implementation plan:
  Stage 1: Shallow Feature Extraction (RepConv, C=32)
  Stage 2: LCSA Backbone (×6 blocks, sparse attention)
  Stage 3: Temporal Consistency (3-frame sliding window)
  Stage 4: Tiny Conditional Decoder (<5M params)

Design decisions:
  - Channel width C=32 (narrower than FlashVSR's C=64 for ASIC efficiency)
  - LCSA with sparsity_ratio=0.3 (70% MAC reduction)
  - RepConv for zero-overhead reparameterization
  - D³SR-inspired lightweight temporal fusion
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional, List, Tuple

from attention.lcsa import LCSAEncoderBlock
from decoder.tcdecoder import TinyConditionalDecoder
from blocks.repconv import RepConv, RepViTBlock


class ShallowFeatureExtractor(nn.Module):
    """
    Stage 1: 3×3 Conv → C=32 (RepConv for reparameterization)
    Input: [B, 3, H, W] LR image
    Output: [B, 32, H, W] shallow features
    """
    def __init__(self, in_ch: int = 3, out_ch: int = 32):
        super().__init__()
        self.conv = RepConv(in_ch, out_ch)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.conv(x)


class TemporalFusion(nn.Module):
    """
    Stage 3: Lightweight 3-frame temporal fusion.
    From document: feat_t = α·feat_{t-1} + β·feat_t + γ·feat_{t+1}
    Learnable weights, simple addition (no extra MAC array needed on ASIC).
    Only caches previous frame features (2 frames total).
    """
    def __init__(self, channels: int = 32):
        super().__init__()
        self.alpha = nn.Parameter(torch.zeros(1))  # weight for prev frame
        self.beta  = nn.Parameter(torch.ones(1))   # weight for current frame
        self.gamma = nn.Parameter(torch.zeros(1))  # weight for next frame

    def forward(self,
                curr: torch.Tensor,
                prev: Optional[torch.Tensor],
                next_: Optional[torch.Tensor]) -> torch.Tensor:
        """
        Args:
            curr:  [B, C, H, W] — current frame features
            prev:  [B, C, H, W] or None
            next_: [B, C, H, W] or None
        Returns:
            [B, C, H, W] fused
        """
        out = self.beta * curr
        if prev is not None:
            out = out + self.alpha * prev
        if next_ is not None:
            out = out + self.gamma * next_
        return out

    def forward_single(self, feat: torch.Tensor) -> torch.Tensor:
        """Single-frame mode: just return the features."""
        return self.beta * feat


class FlashVSR_SR(nn.Module):
    """
    Full FlashVSR-SR architecture for Phase 1 algorithm verification.

    Design (from document Section 6.2, modified for ASIC targets):
      Input:  LR frame [B, 3, H, W] + learnable latent code
      Stage 1: Shallow FE — RepConv, C=32
      Stage 2: LCSA Backbone — 6 blocks, C=32, sparsity=0.3
      Stage 3: Temporal Fusion — 3-frame, learnable
      Stage 4: Tiny Conditional Decoder — <5M params, no VQGAN
      Output: HR frame [B, 3, H*scale, W*scale]

    The LCSA backbone, temporal fusion, and decoder all operate on base_channels=32
    features at full LR spatial resolution — no intermediate latent projection.

    Args:
        in_channels:      Input channels (default 3 for RGB)
        base_channels:    Main feature channels (default 32, narrower for ASIC)
        num_lcsa_blocks: Number of LCSA encoder blocks (default 6)
        num_heads:        Attention heads per LCSA block (default 4)
        window_size:       Attention window size (default 8)
        sparsity_ratio:    Fraction of attention scores kept (default 0.3)
        upscale:          SR scale factor (2 or 4)
    """
    def __init__(self,
                 in_channels: int = 3,
                 base_channels: int = 32,
                 num_lcsa_blocks: int = 6,
                 num_heads: int = 4,
                 window_size: int = 8,
                 sparsity_ratio: float = 0.3,
                 upscale: int = 4):
        super().__init__()
        self.base_channels = base_channels
        self.upscale = upscale
        self.num_lcsa_blocks = num_lcsa_blocks

        # ── Stage 1: Shallow Feature Extraction ──────────────────────────
        self.shallow_fe = ShallowFeatureExtractor(in_channels, base_channels)

        # ── Stage 2: LCSA Backbone ─────────────────────────────────────
        self.lcsa_blocks = nn.ModuleList([
            LCSAEncoderBlock(
                dim=base_channels,
                num_heads=num_heads,
                window_size=window_size,
                sparsity_ratio=sparsity_ratio,
            )
            for _ in range(num_lcsa_blocks)
        ])

        # ── Stage 3: Temporal Fusion ────────────────────────────────────
        self.temporal_fusion = TemporalFusion(channels=base_channels)

        # ── Stage 4: Tiny Conditional Decoder ──────────────────────────
        self.decoder = TinyConditionalDecoder(
            in_channels=base_channels,
            cond_channels=base_channels,
            out_channels=in_channels,
            upscale=upscale,
            hidden_channels=64,
        )

    def forward(self,
                lr_frames: torch.Tensor,
                prev_features: Optional[torch.Tensor] = None,
                next_features: Optional[torch.Tensor] = None,
                use_temporal: bool = True
                ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Args:
            lr_frames: [B, 3, H, W] current LR frame (or [B, F, 3, H, W] for batch)
            prev_features: [B, base_channels, H, W] cached from previous frame
            next_features: [B, base_channels, H, W] (optional, for bidirectional)
            use_temporal: Whether to use temporal fusion

        Returns:
            hr_frame: [B, 3, H*scale, W*scale]
            feat: [B, base_channels, H, W] — cached for next frame
        """
        # Handle single frame or batch
        if lr_frames.dim() == 5:  # [B, F, 3, H, W]
            B, F, C, H, W = lr_frames.shape
            hr_frames = []
            cached = prev_features
            for i in range(F):
                prev = cached if i > 0 else None
                next_f = next_features if i < F - 1 else None
                hr, cached = self.forward_single(
                    lr_frames[:, i], prev, next_f, use_temporal)
                hr_frames.append(hr)
            return torch.stack(hr_frames, dim=1), cached

        # Single frame [B, 3, H, W]
        return self.forward_single(lr_frames, prev_features, next_features, use_temporal)

    def forward_single(self,
                       lr_frame: torch.Tensor,
                       prev_feat: Optional[torch.Tensor] = None,
                       next_feat: Optional[torch.Tensor] = None,
                       use_temporal: bool = True
                       ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Single frame forward."""
        # Stage 1: shallow features
        shallow = self.shallow_fe(lr_frame)                # [B, C=32, H, W]

        # Stage 2: LCSA backbone (works on [B, C, H, W])
        feat = shallow
        for block in self.lcsa_blocks:
            feat = block(feat)                             # [B, C=32, H, W]

        # Stage 3: temporal fusion (operates at full LR resolution, C=32)
        if use_temporal and (prev_feat is not None or next_feat is not None):
            feat = self.temporal_fusion(feat, prev_feat, next_feat)
        elif use_temporal and prev_feat is None and next_feat is None:
            feat = self.temporal_fusion.forward_single(feat)

        # Stage 4: decode to HR  [B, 3, H*scale, W*scale]
        hr = self.decoder(feat, shallow)

        return hr, feat

    def reparameterize(self):
        """
        Recursively fold all RepConv branches in the model.
        Call this after training and before inference/benchmarking.
        """
        for m in self.modules():
            if hasattr(m, 'fold') and callable(m.fold):
                m.fold()
            elif hasattr(m, 'fold_for_inference') and callable(m.fold_for_inference):
                m.fold_for_inference()
        print("[FlashVSR-SR] All reparameterizable layers have been folded.")

    def flops(self, H: int, W: int) -> int:
        """Total FLOPs for one frame [B=1, H, W]."""
        total = 0
        # Stage 1: RepConv 3×3 (input 3, output base_channels)
        total += 2 * H * W * 3 * self.base_channels * 9
        # Stage 2: LCSA blocks
        for block in self.lcsa_blocks:
            total += block.attn.flops(H, W)
            # MetaBlock (SE) + RepConv (3x3)
            # MetaBlock: GAP + 2*Linear
            total += 2 * H * W * self.base_channels # GAP
            mid = max(self.base_channels // 4, 8)
            total += 2 * self.base_channels * mid # Linear 1
            total += 2 * mid * self.base_channels # Linear 2
            # RepConv 3x3
            total += 2 * H * W * self.base_channels * self.base_channels * 9
        # Stage 3: temporal (3 madds per pixel at LR res)
        total += 3 * H * W * self.base_channels * 2
        # Stage 4: decoder
        total += self.decoder.flops(H, W, self.upscale)
        return total


# ──────────────────────────────────────────────────────────────────────────────
# Weight initialization
# ──────────────────────────────────────────────────────────────────────────────
def init_weights(module: nn.Module):
    """Initialize weights with Kaiming for convs, zero for biases."""
    for m in module.modules():
        if isinstance(m, (nn.Conv2d, nn.Linear)):
            nn.init.kaiming_normal_(m.weight, nonlinearity='relu')
            if m.bias is not None:
                nn.init.zeros_(m.bias)
        elif isinstance(m, nn.LayerNorm):
            nn.init.ones_(m.weight)
            nn.init.zeros_(m.bias)


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def model_summary(model: nn.Module, input_size=(1, 3, 540, 960)):
    """Print model summary."""
    print(f"\n{'='*60}")
    print(f" Model: {model.__class__.__name__}")
    print(f" Parameters: {count_parameters(model):,}")
    print(f" FLOPs (540p→4K): {model.flops(540, 960):,}")
    print(f" FLOPs (720p→4K): {model.flops(720, 1280):,}")
    print(f"{'='*60}")
    print(f"{'Stage':<25} {'Layer':<20} {'Params':>12}")
    print(f"{'-'*60}")
    for name, submodel in [
        ("Shallow FE", model.shallow_fe),
        ("LCSA Backbone", model.lcsa_blocks),
        ("Temporal Fusion", model.temporal_fusion),
        ("Decoder", model.decoder),
    ]:
        n_params = count_parameters(submodel)
        print(f"  {name:<23} {type(submodel).__name__:<20} {n_params:>12,}")
    print(f"{'='*60}\n")
