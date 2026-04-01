"""
Teacher Model Wrapper for Distillation
======================================
Wraps a pre-trained high-quality VSR model (FlashVSR-v1.1) to generate
soft targets for the Phase 1 student model.

Supports:
  - Dynamic inference: Run the teacher model on the fly (slow, high VRAM)
  - Offline caching:  Read/write teacher outputs to disk (fast, disk intensive)
  - Feature extraction: Extract intermediate features for DistillationLoss

Usage:
    teacher = TeacherWrapper(config['teacher'], device='cuda')
    teacher_hr, teacher_feat = teacher(lr_frame)
"""

import os
from pathlib import Path
from typing import Optional, Tuple, Dict

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


class TeacherWrapper(nn.Module):
    """
    Teacher wrapper that manages a high-quality (but heavy) VSR model.

    Args:
        config:    'teacher' section from train_config.yaml
        device:    Torch device to run the teacher on
    """
    def __init__(self, config: dict, device: str = 'cuda'):
        super().__init__()
        self.enabled = config.get('enabled', False)
        self.cache_dir = Path(config.get('cache_dir', '~/data/teacher_cache')).expanduser()
        self.pipeline_path = config.get('pipeline_path')
        self.device = device

        self.teacher_model = None
        if self.enabled:
            self._init_teacher()

        if self.enabled and not self.cache_dir.exists():
            self.cache_dir.mkdir(parents=True, exist_ok=True)
            print(f"[Teacher] Created cache directory: {self.cache_dir}")

    def _init_teacher(self):
        """
        Loads the FlashVSR-v1.1 teacher model.
        In Phase 1 verification, we may mock this if the actual weights aren't here.
        """
        print(f"[Teacher] Initializing FlashVSR-v1.1 from: {self.pipeline_path}")
        # Placeholder for actual teacher loading logic.
        # If the actual model isn't available, we'll log a warning and use
        # identity/bicubic to avoid breaking the pipeline.
        try:
            # Here we would normally import the model from pipeline_path
            # For now, we'll create a dummy high-quality model (or a pass-through)
            self.teacher_model = None  # TODO: Load actual model
            print("[Teacher] NOTE: Teacher model loading placeholder (not implemented yet)")
        except Exception as e:
            print(f"[Teacher] Error loading model: {e}")

    def forward(self,
                lr: torch.Tensor,
                cache_key: Optional[str] = None
                ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        """
        Args:
            lr: [B, 3, H, W] student LR input
            cache_key: Unique identifier for the input (e.g. filename_idx)
                       to enable/disable caching.
        Returns:
            (hr, feat): Teacher output and (optional) intermediate features.
        """
        if not self.enabled:
            return lr, None  # Or some dummy if disabled

        # 1. Try to load from cache
        if cache_key:
            hr_cached = self._load_from_cache(cache_key)
            if hr_cached is not None:
                return hr_cached.to(self.device), None

        # 2. Dynamic inference
        hr, feat = self._inference(lr)

        # 3. Save to cache
        if cache_key and hr is not None:
            self._save_to_cache(hr, cache_key)

        return hr, feat

    @torch.no_grad()
    def _inference(self, lr: torch.Tensor) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        """Run teacher inference."""
        if self.teacher_model is not None:
            # Actual teacher inference:
            # return self.teacher_model(lr)
            pass

        # Fallback: if no teacher model, return something close to GT (or just use GT)
        # In a real distillation setup, this would be the actual pre-trained model.
        return F.interpolate(lr, scale_factor=4, mode='bicubic', align_corners=False), None

    def _save_to_cache(self, hr: torch.Tensor, key: str):
        """Save teacher output as a compressed NPZ or PNG."""
        path = self.cache_dir / f"{key}.png"
        if path.exists():
            return

        # [B, 3, H, W] [-1, 1] → [H, W, 3] uint8
        img = hr[0].detach().cpu().permute(1, 2, 0).numpy()
        img = ((img + 1.0) * 127.5).clip(0, 255).astype(np.uint8)
        img = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
        cv2.imwrite(str(path), img)

    def _load_from_cache(self, key: str) -> Optional[torch.Tensor]:
        """Load teacher output from disk."""
        path = self.cache_dir / f"{key}.png"
        if not path.exists():
            return None

        img = cv2.imread(str(path))
        if img is None:
            return None

        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        t = torch.from_numpy(img).permute(2, 0, 1).float()
        return (t / 127.5 - 1.0).unsqueeze(0)  # [1, 3, H, W]


class DistillationWrapper(nn.Module):
    """
    Higher-level wrapper that encapsulates both student and teacher.
    Simplifies the distillation logic in the training loop.
    """
    def __init__(self, student: nn.Module, teacher_cfg: dict):
        super().__init__()
        self.student = student
        self.teacher = TeacherWrapper(teacher_cfg)

    def forward(self,
                lr: torch.Tensor,
                lr_prev: Optional[torch.Tensor] = None,
                lr_next: Optional[torch.Tensor] = None,
                cache_key: Optional[str] = None
                ) -> Dict[str, torch.Tensor]:
        """
        Runs both student and teacher (if enabled) and returns all outputs needed for loss.
        """
        # Student forward
        student_hr, student_feat = self.student.forward_single(lr, lr_prev, lr_next)

        # Teacher forward (optional)
        teacher_hr, teacher_feat = None, None
        if self.teacher.enabled:
            teacher_hr, teacher_feat = self.teacher(lr, cache_key=cache_key)

        return {
            'student_hr': student_hr,
            'student_feat': student_feat,
            'teacher_hr': teacher_hr,
            'teacher_feat': teacher_feat,
        }
