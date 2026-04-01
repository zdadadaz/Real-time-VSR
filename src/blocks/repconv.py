"""
RepConv: Reparameterizable 3×3 Conv Block
==========================================
From the document Section 5.3 (XJTU-AIR RVSR):
  - Multi-branch at training (3×3 + 1×1 + identity)
  - Equivalent to single 3×3 conv at inference via reparameterization
  - Eliminates branch overhead completely at inference

Reference: "RVSR: AIS 2024 Challenge Real-Time 4K Super-Resolution"
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class RepConv(nn.Module):
    """
    Reparameterizable Conv Block (training forward / eval forward).

    Training forward: runs 3 branches →相加
      branch_0: 3×3 conv (main)
      branch_1: 1×1 conv (identity approximation)
      branch_2: identity shortcut (if in_channels == out_channels)

    Inference forward (after fold()):
      single fused 3×3 conv — no extra memory, no branch cost.

    Usage:
      block = RepConv(in_channels=64, out_channels=64)
      # Training
      out = block(x)
      # Inference — fold branches into main conv
      block.eval()
      block.fused_conv = block.fold_for_inference()
    """
    def __init__(self, in_ch: int, out_ch: int, groups: int = 1, bias: bool = False):
        super().__init__()
        assert in_ch == out_ch or groups == 1, \
            "groups != 1 only supported when in_ch == out_ch"

        # Main branch: 3×3 conv
        self.conv3x3 = nn.Conv2d(in_ch, out_ch, 3, padding=1, groups=groups, bias=bias)

        # Secondary branch: 1×1 conv (learns residual correction)
        self.conv1x1 = nn.Conv2d(in_ch, out_ch, 1, padding=0, groups=groups, bias=bias)

        # Identity branch: present when in_ch == out_ch
        self.use_identity = (in_ch == out_ch)

        # Learned scalar to weight identity contribution
        if self.use_identity:
            self.alpha = nn.Parameter(torch.zeros(1))

        self._folded = False

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.training:
            out = self.conv3x3(x)
            out = out + self.conv1x1(x)
            if self.use_identity:
                out = out + self.alpha * x
            return out
        else:
            # After folding: single fused conv
            if self._folded and hasattr(self, 'fused_conv'):
                return self.fused_conv(x)
            else:
                # Not yet folded: fallback to direct computation
                out = self.conv3x3(x)
                out = out + self.conv1x1(x)
                if self.use_identity:
                    out = out + self.alpha * x
                return out

    def fold_for_inference(self) -> nn.Conv2d:
        """
        Fold all branches into a single Conv2d.
        Conv(w1, x) + Conv(w2, x) + alpha*identity(x)
          → Conv(w1 + w2 + alpha*eye, x)

        Returns the fused conv; replaces forward().
        """
        w3 = self.conv3x3.weight           # [out_ch, in_ch/groups, 3, 3]
        w1 = self.conv1x1.weight           # [out_ch, in_ch/groups, 1, 1]
        b3 = self.conv3x3.bias
        b1 = self.conv1x1.bias

        groups = self.conv3x3.groups
        in_ch = self.conv3x3.in_channels
        out_ch = self.conv3x3.out_channels
        pad = self.conv3x3.padding[0]

        # Expand 1×1 → 3×3 with zero-padding
        w1_expanded = torch.zeros_like(w3)
        w1_expanded[:, :, 1:2, 1:2] = w1   # center pixel only
        # w1 already [out_ch, in_ch/groups, 1, 1]; broadcast to fill [3,3] kernel

        # Fuse weights: w3 + w1_expanded
        w_fused = w3 + w1_expanded

        # Bias: b3 + b1 (both or none)
        if b3 is not None and b1 is not None:
            b_fused = b3 + b1
        elif b3 is not None:
            b_fused = b3
        elif b1 is not None:
            b_fused = b1
        else:
            b_fused = None

        # Add identity: alpha * I (identity matrix → Dirac kernel at [1,1] center)
        if self.use_identity:
            identity_kernel = torch.zeros_like(w_fused)
            for c in range(min(out_ch, in_ch * groups)):
                g = c // (in_ch // groups) if groups > 1 else 0
                oc = c if groups == 1 else c
                identity_kernel[oc, c % in_ch if groups == 1 else c % (in_ch // groups),
                                1, 1] = self.alpha.item()
            w_fused = w_fused + identity_kernel

        fused = nn.Conv2d(in_ch, out_ch, 3, padding=pad,
                          groups=groups, bias=(b_fused is not None),
                          device=w_fused.device, dtype=w_fused.dtype)
        fused.weight.data = w_fused
        if b_fused is not None:
            fused.bias.data = b_fused

        self._folded = True
        self.fused_conv = fused
        return fused

    def extra_repr(self):
        return f"in_ch={self.conv3x3.in_channels}, out_ch={self.conv3x3.out_channels}, " \
               f"groups={self.conv3x3.groups}, use_identity={self.use_identity}"


# ──────────────────────────────────────────────────────────────────────────────
# MetaBlock: channel-mixing (仿 RVSR MetaBlock)
# ──────────────────────────────────────────────────────────────────────────────
class MetaBlock(nn.Module):
    """
    MetaBlock from RVSR: channel mixing via Squeeze-Excitation + channel attention.
    Lightweight alternative to heavy FFN.

    Forward:
      x → Global AvgPool → FC(→C/4) → SiLU → FC(→C) → Sigmoid → scale → residual
    """
    def __init__(self, channels: int, reduction: int = 4):
        super().__init__()
        mid = max(channels // reduction, 8)
        self.se = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(channels, mid),
            nn.SiLU(inplace=True),
            nn.Linear(mid, channels),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * self.se(x).view(x.size(0), x.size(1), 1, 1)


# ──────────────────────────────────────────────────────────────────────────────
# RepViT Block: MetaBlock + RepConv (from RVSR design)
# ──────────────────────────────────────────────────────────────────────────────
class RepViTBlock(nn.Module):
    """
    RepViT Block used in AIS 2024 RVSR:
      x → MetaBlock(channels) → RepConv(channels) → output (+ residual)

    Two paths are reparameterized into a single 3×3 conv at inference.
    """
    def __init__(self, channels: int, se_reduction: int = 4):
        super().__init__()
        self.meta = MetaBlock(channels, se_reduction)
        self.repconv = RepConv(channels, channels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = x
        x = self.meta(x)
        x = self.repconv(x)
        return x + residual

    def fold(self):
        """Call after training to fold branches into main conv."""
        self.repconv.fused_conv = self.repconv.fold_for_inference()
        self.repconv._folded = True
