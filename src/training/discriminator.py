"""
PatchGAN Discriminator
======================
70×70 PatchGAN discriminator with spectral normalization.
Used as the adversarial training signal for the student model.

Architecture:
  Conv(3→64, 4, stride=2) → LReLU
  Conv(64→128, 4, stride=2) → SpectralNorm → BN → LReLU
  Conv(128→256, 4, stride=2) → SpectralNorm → BN → LReLU
  Conv(256→512, 4, stride=1) → SpectralNorm → BN → LReLU
  Conv(512→1, 4, stride=1)   → raw logit (no sigmoid; LSGAN uses MSE)

Uses LSGAN loss (see losses.py:LSGANLoss) which is more stable than BCE.
Spectral normalization prevents discriminator from overpowering the generator.

Note: The full D3SR diffusion discriminator (~2GB VRAM) is deferred to Phase 2.
"""

import torch
import torch.nn as nn
from torch.nn.utils import spectral_norm


def _conv_block(in_ch: int, out_ch: int,
                kernel: int = 4, stride: int = 2,
                use_sn: bool = True, use_bn: bool = True) -> nn.Sequential:
    """Conv → (SpectralNorm) → (BatchNorm) → LeakyReLU."""
    conv = nn.Conv2d(in_ch, out_ch, kernel, stride=stride,
                     padding=kernel // 2, bias=not use_bn)
    if use_sn:
        conv = spectral_norm(conv)
    layers = [conv]
    if use_bn:
        layers.append(nn.BatchNorm2d(out_ch))
    layers.append(nn.LeakyReLU(0.2, inplace=True))
    return nn.Sequential(*layers)


class PatchDiscriminator(nn.Module):
    """
    70×70 PatchGAN discriminator.
    Input: [B, 3, H, W] image in [-1, 1]
    Output: [B, 1, H', W'] patch-level real/fake scores (unnormalized logits)
    """
    def __init__(self, in_channels: int = 3, base_filters: int = 64):
        super().__init__()
        nf = base_filters
        self.net = nn.Sequential(
            # Layer 1: no BN on first layer (standard practice)
            _conv_block(in_channels, nf,     kernel=4, stride=2, use_sn=False, use_bn=False),
            # Layer 2
            _conv_block(nf,          nf * 2, kernel=4, stride=2, use_sn=True,  use_bn=True),
            # Layer 3
            _conv_block(nf * 2,      nf * 4, kernel=4, stride=2, use_sn=True,  use_bn=True),
            # Layer 4: stride=1 for 70×70 receptive field
            _conv_block(nf * 4,      nf * 8, kernel=4, stride=1, use_sn=True,  use_bn=True),
            # Output: patch logits
            spectral_norm(
                nn.Conv2d(nf * 8, 1, kernel_size=4, stride=1, padding=2)
            ),
        )
        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.normal_(m.weight, 0.0, 0.02)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)
