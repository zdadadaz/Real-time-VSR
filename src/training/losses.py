"""
Training Losses
===============
Loss stack for FlashVSR Phase 1 student training:

  1. CharbonnierLoss  — robust pixel reconstruction (replaces L1/L2)
  2. VGGPerceptualLoss — pretrained VGG16 relu3_4 feature matching
  3. LSGANLoss        — least-squares GAN for generator/discriminator
  4. DistillationLoss — teacher output + feature-level L2 matching
  5. TotalLoss        — weighted sum, reads weights from train_config.yaml

All losses operate on tensors in [-1, 1] range.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


# ─────────────────────────────────────────────────────────────────────────────
# Charbonnier loss (robust L1 replacement)
# ─────────────────────────────────────────────────────────────────────────────

class CharbonnierLoss(nn.Module):
    """sqrt(|x|² + ε²) — differentiable at zero, more robust than L1 to outliers."""
    def __init__(self, eps: float = 1e-3):
        super().__init__()
        self.eps = eps

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        diff = pred - target
        return torch.mean(torch.sqrt(diff ** 2 + self.eps ** 2))


# ─────────────────────────────────────────────────────────────────────────────
# VGG perceptual loss
# ─────────────────────────────────────────────────────────────────────────────

class VGGPerceptualLoss(nn.Module):
    """
    Perceptual loss using frozen VGG16 relu3_4 features (layer index 16).
    Inputs should be in [-1, 1]; they are renormalized to ImageNet stats internally.
    """
    def __init__(self):
        super().__init__()
        import torchvision.models as tvm
        vgg = tvm.vgg16(weights=tvm.VGG16_Weights.IMAGENET1K_V1)
        self.feature_extractor = nn.Sequential(*list(vgg.features[:16]))
        for p in self.parameters():
            p.requires_grad_(False)

        # ImageNet normalization (applied before VGG)
        self.register_buffer('mean', torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer('std',  torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))

    def _normalize(self, x: torch.Tensor) -> torch.Tensor:
        """[-1, 1] → [0, 1] → ImageNet normalized."""
        x = (x + 1.0) * 0.5
        return (x - self.mean) / self.std

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        pred_feat   = self.feature_extractor(self._normalize(pred))
        target_feat = self.feature_extractor(self._normalize(target))
        return F.l1_loss(pred_feat, target_feat)


# ─────────────────────────────────────────────────────────────────────────────
# LSGAN losses
# ─────────────────────────────────────────────────────────────────────────────

class LSGANLoss:
    """Least-squares GAN losses. Stateless — just functions."""

    @staticmethod
    def generator(fake_score: torch.Tensor) -> torch.Tensor:
        """Generator wants D(fake) → 1."""
        return 0.5 * ((fake_score - 1.0) ** 2).mean()

    @staticmethod
    def discriminator(real_score: torch.Tensor,
                      fake_score: torch.Tensor) -> torch.Tensor:
        """D wants D(real) → 1, D(fake) → 0."""
        return (0.5 * ((real_score - 1.0) ** 2).mean() +
                0.5 * (fake_score ** 2).mean())


# ─────────────────────────────────────────────────────────────────────────────
# Distillation loss
# ─────────────────────────────────────────────────────────────────────────────

class DistillationLoss(nn.Module):
    """
    Teacher-student distillation:
      output_match: L1(student_hr, teacher_hr)      — output-level
      feature_match: L2(student_feat, teacher_feat)  — intermediate features

    Teacher HR comes from offline-cached FlashVSR-v1.1 outputs (see teacher.py).
    Feature matching is optional; set feature_weight=0.0 to disable.
    """
    def __init__(self, output_weight: float = 1.0, feature_weight: float = 0.5):
        super().__init__()
        self.output_weight  = output_weight
        self.feature_weight = feature_weight

    def forward(self,
                student_hr: torch.Tensor,
                teacher_hr: torch.Tensor,
                student_feat: torch.Tensor = None,
                teacher_feat: torch.Tensor = None) -> torch.Tensor:
        loss = self.output_weight * F.l1_loss(student_hr, teacher_hr)
        if student_feat is not None and teacher_feat is not None and self.feature_weight > 0:
            # Resize if spatial dims differ (teacher may operate at different scale)
            if student_feat.shape != teacher_feat.shape:
                teacher_feat = F.interpolate(teacher_feat, size=student_feat.shape[2:],
                                             mode='bilinear', align_corners=False)
            loss = loss + self.feature_weight * F.mse_loss(student_feat, teacher_feat)
        return loss


# ─────────────────────────────────────────────────────────────────────────────
# Total loss (weighted sum)
# ─────────────────────────────────────────────────────────────────────────────

class TotalLoss(nn.Module):
    """
    Weighted sum of all losses. Reads weights from train_config.yaml 'loss' section.

    Adversarial and distillation losses are gated by epoch:
      adversarial: enabled at epoch >= adversarial_start_epoch
      distillation: enabled at epoch >= distill_start_epoch (and teacher_hr provided)
    """
    def __init__(self, loss_cfg: dict, device: str = 'cuda'):
        super().__init__()
        self.pixel_w    = loss_cfg.get('pixel_weight',       1.0)
        self.percept_w  = loss_cfg.get('perceptual_weight',  0.1)
        self.distill_w  = loss_cfg.get('distillation_weight', 0.1)
        self.adv_start  = loss_cfg.get('adversarial_start_epoch', 20)
        self.distill_start = loss_cfg.get('distill_start_epoch', 10)

        self.pixel_loss    = CharbonnierLoss()
        self.percept_loss  = VGGPerceptualLoss()
        self.distill_loss  = DistillationLoss()

        self.pixel_loss.to(device)
        self.percept_loss.to(device)

    def forward(self,
                pred: torch.Tensor,
                target: torch.Tensor,
                teacher_hr: torch.Tensor = None,
                epoch: int = 0) -> torch.Tensor:
        loss = self.pixel_w * self.pixel_loss(pred, target)
        loss = loss + self.percept_w * self.percept_loss(pred, target)

        if teacher_hr is not None and epoch >= self.distill_start:
            loss = loss + self.distill_w * self.distill_loss(pred, teacher_hr)

        return loss
