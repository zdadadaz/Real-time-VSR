"""
Tiny Conditional Decoder (TCDecoder)
====================================
From document Section 4.4 — FlashVSR key breakthrough:
  - VQGAN Decoder: ~100M params (GroupNorm, codebook lookup)
  - Tiny Conditional Decoder: <5M params
  - Key insight: conditional on LR features, not full codebook decode
  - No GroupNorm, no codebook → ASIC-friendly

Architecture:
  Conditional feature fusion (LR × SR features)
    → PixelShuffle ×4 (from latent space to HR)
    → Lightweight residual blocks (C=32→64)
    → 1×1 conv → RGB output

Reference: FlashVSR TCDecoder.py (adapted for ASIC-SR project)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional, Tuple


class PixelShuffle3d(nn.Module):
    """PixelShuffle for 3D tensors [B, C, F, H, W]."""
    def __init__(self, upscale_factor: int):
        super().__init__()
        self.upscale_factor = upscale_factor

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B, C, F, H, W]  or  [B, C, H, W]
        if x.dim() == 4:
            return F.pixel_shuffle(x, self.upscale_factor)
        elif x.dim() == 5:
            B, C, F_ch, H, W = x.shape
            x = x.permute(0, 1, 3, 4, 2).contiguous()   # [B, C, H, W, F]
            x = F.pixel_shuffle(x, self.upscale_factor)    # [B, C*k*k, H*k, W*k]
            x = x.permute(0, 1, 4, 2, 3).contiguous()   # [B, C*k*k, F_ch*k, H*k, W*k]
            return x
        raise ValueError(f"Expected 4D or 5D tensor, got {x.dim()}D")


class TinyConvBlock(nn.Module):
    """Lightweight residual conv block for the decoder."""
    def __init__(self, in_ch: int, out_ch: int):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, 3, padding=1, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_ch, out_ch, 3, padding=1, bias=False),
        )
        self.skip = nn.Conv2d(in_ch, out_ch, 1, bias=False) if in_ch != out_ch \
                    else nn.Identity()
        self.act = nn.ReLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.act(self.conv(x) + self.skip(x))


class ConditionalScaleBlock(nn.Module):
    """
    Feature modulation: SR_feat = SR_feat + gamma * LR_feat
    Learns gamma, beta to modulate SR features conditioned on LR.
    """
    def __init__(self, channels: int):
        super().__init__()
        self.gamma = nn.Parameter(torch.ones(1, channels, 1, 1))
        self.beta  = nn.Parameter(torch.zeros(1, channels, 1, 1))

    def forward(self, sr: torch.Tensor, lr: torch.Tensor) -> torch.Tensor:
        return sr + self.gamma * lr + self.beta


class TinyConditionalDecoder(nn.Module):
    """
    Tiny Conditional Decoder — from FlashVSR.
    Takes:
      - sr_feat: [B, in_channels=32, H, W]  — LCSA backbone features at LR resolution
      - lr_feat: [B, cond_channels=32, H, W]  — shallow FE features for conditioning
    Returns:
      - [B, 3, H*upscale, W*upscale] HR image via two PixelShuffle ×2 steps
    """
    def __init__(self,
                 in_channels: int = 32,    # LCSA backbone output channels
                 cond_channels: int = 32,  # Shallow FE feature channels
                 out_channels: int = 3,
                 upscale: int = 4,
                 hidden_channels: int = 64):
        super().__init__()
        self.upscale = upscale

        # Condition projection: project shallow FE features → in_channels for additive conditioning
        self.cond_proj = nn.Sequential(
            nn.Conv2d(cond_channels, in_channels, 1, bias=False),
            nn.ReLU(inplace=True),
        )

        # Upsample ×4 via two PixelShuffle ×2 steps
        # Step 1: in_channels → 128ch → PixelShuffle(2) → 32ch, 2× spatial
        self.up1 = nn.Sequential(
            nn.Conv2d(in_channels, 128, 1, bias=False),
            nn.ReLU(inplace=True),
        )
        self.pixel_shuffle1 = PixelShuffle3d(2)  # 128ch → 32ch, 2× spatial

        # Step 2: 32ch → 64ch → PixelShuffle(2) → 16ch, 4× spatial total
        self.up2 = nn.Sequential(
            nn.Conv2d(32, 64, 1, bias=False),
            nn.ReLU(inplace=True),
        )
        self.pixel_shuffle2 = PixelShuffle3d(2)  # 64ch → 16ch, 2× spatial

        # Fallback for 2× upscale: just step 1
        if upscale == 2:
            self.up_final = nn.Conv2d(32, hidden_channels, 1, bias=False)
        else:
            self.up_final = nn.Conv2d(16, hidden_channels, 1, bias=False)

        # Residual refinement blocks
        n_blocks = 2
        self.blocks = nn.ModuleList([
            TinyConvBlock(hidden_channels, hidden_channels)
            for _ in range(n_blocks)
        ])


        # Final 1×1 → RGB
        final_ch = hidden_channels
        self.to_rgb = nn.Conv2d(final_ch, out_channels, 1)

        # Clamp output to reasonable range
        self.clamp = nn.Hardtanh(min_val=-1.0, max_val=1.0)

    def forward(self,
                sr_feat: torch.Tensor,
                lr_feat: Optional[torch.Tensor] = None) -> torch.Tensor:
        """
        Args:
            sr_feat: [B, in_channels=32, H, W] — LCSA backbone output at LR resolution
            lr_feat: [B, cond_channels=32, H, W] — shallow FE output for conditioning
        Returns:
            [B, 3, H*scale, W*scale] — HR output
        """
        # Additive conditioning from shallow features (same spatial size)
        if lr_feat is not None:
            lr_feat_proj = self.cond_proj(lr_feat)  # [B, 32, H, W] → [B, in_channels, H, W]
            x = sr_feat + lr_feat_proj * 0.5
        else:
            x = sr_feat
        x = self.up1(x); x = self.pixel_shuffle1(x)   # [B, 32, 2H, 2W]
        x = self.up2(x); x = self.pixel_shuffle2(x)   # [B, 16, 4H, 4W]
        x = self.up_final(x)                            # [B, hidden, 4H, 4W]

        # Refinement
        for block in self.blocks:
            x = block(x)

        rgb = self.to_rgb(x)
        return self.clamp(rgb)

    def flops(self, H: int, W: int, scale: int = 4) -> int:
        """Approximate FLOPs for a forward pass."""
        h, w = H, W  # input is at LR resolution
        # Output spatial size
        HR_H, HR_W = H * scale, W * scale

        # 1. cond_proj (1x1 conv)
        cond_flops = 2 * h * w * self.cond_proj[0].in_channels * self.cond_proj[0].out_channels
        
        # 2. up1 (1x1 conv)
        up1_flops = 2 * h * w * self.up1[0].in_channels * self.up1[0].out_channels
        
        # 3. up2 (1x1 conv on 2x upsampled features)
        up2_flops = 2 * (h*2) * (w*2) * self.up2[0].in_channels * self.up2[0].out_channels
        
        # 4. up_final (1x1 conv on 4x upsampled features)
        up_final_flops = 2 * HR_H * HR_W * self.up_final.in_channels * self.up_final.out_channels
        
        # 5. blocks (3x3 convs on 4x upsampled features)
        block_flops = 0
        for block in self.blocks:
            # Each block has two 3x3 convs
            block_flops += 2 * HR_H * HR_W * block.conv[0].in_channels * block.conv[0].out_channels * 9
            block_flops += 2 * HR_H * HR_W * block.conv[2].in_channels * block.conv[2].out_channels * 9
            # Skip connection if it's a conv1x1
            if not isinstance(block.skip, nn.Identity):
                block_flops += 2 * HR_H * HR_W * block.skip.in_channels * block.skip.out_channels

        # 6. to_rgb (1x1 conv)
        to_rgb_flops = 2 * HR_H * HR_W * self.to_rgb.in_channels * self.to_rgb.out_channels

        return cond_flops + up1_flops + up2_flops + up_final_flops + block_flops + to_rgb_flops


class TinyDecoderForEval(nn.Module):
    """
    Standalone decoder wrapper for evaluation / PTQ simulation.
    Wraps TCDecoder to accept SR feat + shallow feat.
    """
    def __init__(self, latent_channels: int = 32, **kwargs):
        super().__init__()
        self.decoder = TinyConditionalDecoder(in_channels=latent_channels, **kwargs)
        self._latent_channels = latent_channels

    def forward(self, latent: torch.Tensor, lr_image: torch.Tensor) -> torch.Tensor:
        return self.decoder(latent, lr_image)

    @property
    def out_channels(self) -> int:
        return 3

    def flops(self, H: int, W: int, scale: int = 4) -> int:
        """Approximate FLOPs for a forward pass."""
        return self.decoder.flops(H // scale, W // scale, scale)
