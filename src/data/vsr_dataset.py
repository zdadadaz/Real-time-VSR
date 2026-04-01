"""
VSR Dataset Pipeline
====================
Provides image and video SR datasets with realistic degradation for training.

Degradation pipeline: HR → bicubic(1/scale) → JPEG(q=50-90) → noise(σ=5-25) → LR
This matches real-world compressed video and is harder than pure bicubic downsampling.

Classes:
  DegradationPipeline  — applies random degradations to an HR image to produce LR
  VSRImageDataset      — single-frame image SR (DIV2K, Flickr2K)
  VSRVideoDataset      — 3-frame sliding window video SR (REDS, VIMEO-90K)
  build_dataloader     — factory that reads configs/train_config.yaml
"""

import os
import random
from pathlib import Path
from typing import Optional, List, Tuple, Dict

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
import torch.nn.functional as F


# ─────────────────────────────────────────────────────────────────────────────
# Degradation pipeline
# ─────────────────────────────────────────────────────────────────────────────

class DegradationPipeline:
    """
    Applies a degradation chain to an HR crop to produce an LR pair:
      HR → bicubic downsample (1/scale) → JPEG compress → add Gaussian noise

    All operations are done in numpy uint8 to match real-world artifact statistics.
    """
    def __init__(self,
                 scale: int = 4,
                 jpeg_quality_range: Tuple[int, int] = (50, 90),
                 noise_sigma_range: Tuple[float, float] = (5.0, 25.0),
                 apply_jpeg: bool = True,
                 apply_noise: bool = True):
        self.scale = scale
        self.jpeg_quality_range = jpeg_quality_range
        self.noise_sigma_range = noise_sigma_range
        self.apply_jpeg = apply_jpeg
        self.apply_noise = apply_noise

    def __call__(self, hr_crop: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """
        Args:
            hr_crop: uint8 [H, W, 3] BGR image crop
        Returns:
            (lr, hr): both uint8 [H//scale, W//scale, 3] and [H, W, 3]
        """
        H, W = hr_crop.shape[:2]
        lr_h, lr_w = H // self.scale, W // self.scale

        # Bicubic downsample
        lr = cv2.resize(hr_crop, (lr_w, lr_h), interpolation=cv2.INTER_CUBIC)

        # JPEG compression artifacts
        if self.apply_jpeg:
            q = random.randint(*self.jpeg_quality_range)
            encode_param = [int(cv2.IMWRITE_JPEG_QUALITY), q]
            _, buf = cv2.imencode('.jpg', lr, encode_param)
            lr = cv2.imdecode(buf, cv2.IMREAD_COLOR)

        # Gaussian noise
        if self.apply_noise:
            sigma = random.uniform(*self.noise_sigma_range)
            noise = np.random.randn(*lr.shape).astype(np.float32) * sigma
            lr = np.clip(lr.astype(np.float32) + noise, 0, 255).astype(np.uint8)

        return lr, hr_crop


# ─────────────────────────────────────────────────────────────────────────────
# Image SR dataset (single-frame)
# ─────────────────────────────────────────────────────────────────────────────

class VSRImageDataset(Dataset):
    """
    Single-frame image SR dataset for early training (no temporal context).
    Supports DIV2K, Flickr2K, or any directory of HR images.

    Each __getitem__ returns a random patch pair (lr, hr) in [-1, 1].
    """
    EXTENSIONS = {'.png', '.jpg', '.jpeg', '.bmp', '.tif', '.tiff'}

    def __init__(self,
                 hr_dirs: List[str],
                 scale: int = 4,
                 patch_size: int = 128,
                 degradation: Optional[DegradationPipeline] = None,
                 augment: bool = True):
        """
        Args:
            hr_dirs:    List of directories containing HR images
            scale:      SR scale factor
            patch_size: LR patch size (HR patch = patch_size * scale)
            degradation: DegradationPipeline; created with defaults if None
            augment:    Enable random flip/rotation augmentation
        """
        self.scale = scale
        self.patch_size = patch_size
        self.hr_patch_size = patch_size * scale
        self.augment = augment
        self.degradation = degradation or DegradationPipeline(scale=scale)

        self.image_paths: List[Path] = []
        for d in hr_dirs:
            root = Path(d)
            if not root.exists():
                raise FileNotFoundError(f"HR directory not found: {d}")
            for p in sorted(root.rglob('*')):
                if p.suffix.lower() in self.EXTENSIONS:
                    self.image_paths.append(p)

        if len(self.image_paths) == 0:
            raise RuntimeError(f"No images found in: {hr_dirs}")

    def __len__(self) -> int:
        return len(self.image_paths)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        img = cv2.imread(str(self.image_paths[idx]))
        if img is None:
            raise IOError(f"Could not read: {self.image_paths[idx]}")

        # Random crop at HR resolution
        H, W = img.shape[:2]
        if H < self.hr_patch_size or W < self.hr_patch_size:
            img = cv2.resize(img, (max(W, self.hr_patch_size), max(H, self.hr_patch_size)),
                             interpolation=cv2.INTER_CUBIC)
            H, W = img.shape[:2]

        top  = random.randint(0, H - self.hr_patch_size)
        left = random.randint(0, W - self.hr_patch_size)
        hr_crop = img[top:top + self.hr_patch_size, left:left + self.hr_patch_size]

        # Degrade to get LR
        lr, hr = self.degradation(hr_crop)

        # Augment
        if self.augment:
            lr, hr = self._augment(lr, hr)

        return {
            'lr':  self._to_tensor(lr),
            'hr':  self._to_tensor(hr),
        }

    def _augment(self, lr: np.ndarray, hr: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Random horizontal flip and 90° rotation."""
        if random.random() < 0.5:
            lr = cv2.flip(lr, 1)
            hr = cv2.flip(hr, 1)
        k = random.randint(0, 3)
        if k > 0:
            lr = np.rot90(lr, k).copy()
            hr = np.rot90(hr, k).copy()
        return lr, hr

    @staticmethod
    def _to_tensor(img: np.ndarray) -> torch.Tensor:
        """BGR uint8 → RGB float32 tensor in [-1, 1]."""
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        t = torch.from_numpy(img).permute(2, 0, 1).float()
        return t / 127.5 - 1.0


# ─────────────────────────────────────────────────────────────────────────────
# Video SR dataset (3-frame sliding window)
# ─────────────────────────────────────────────────────────────────────────────

class VSRVideoDataset(Dataset):
    """
    3-frame sliding window video SR dataset for temporal training.
    Supports REDS (clip directories) and VIMEO-90K (triplet structure).

    Each __getitem__ returns (lr_prev, lr_curr, lr_next, hr_curr) in [-1, 1].
    Clips are loaded lazily from frame directories.

    Expected directory structure (REDS-style):
        video_dir/
          clip_000/
            frame_000.png
            frame_001.png
            ...
          clip_001/
            ...
    """
    EXTENSIONS = {'.png', '.jpg', '.jpeg'}

    def __init__(self,
                 video_dirs: List[str],
                 scale: int = 4,
                 patch_size: int = 128,
                 degradation: Optional[DegradationPipeline] = None,
                 augment: bool = True):
        self.scale = scale
        self.patch_size = patch_size
        self.hr_patch_size = patch_size * scale
        self.augment = augment
        self.degradation = degradation or DegradationPipeline(scale=scale)

        # Build list of (clip_dir, frame_idx) for all valid triplets
        self.triplets: List[Tuple[Path, int]] = []
        for vd in video_dirs:
            root = Path(vd)
            if not root.exists():
                raise FileNotFoundError(f"Video directory not found: {vd}")
            for clip_dir in sorted(root.iterdir()):
                if not clip_dir.is_dir():
                    continue
                frames = sorted([
                    p for p in clip_dir.iterdir()
                    if p.suffix.lower() in self.EXTENSIONS
                ])
                # All frames with valid prev and next (indices 1 to N-2)
                for i in range(1, len(frames) - 1):
                    self.triplets.append((frames[i-1], frames[i], frames[i+1]))

        if len(self.triplets) == 0:
            raise RuntimeError(f"No valid frame triplets found in: {video_dirs}")

    def __len__(self) -> int:
        return len(self.triplets)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        prev_path, curr_path, next_path = self.triplets[idx]

        hr_prev = cv2.imread(str(prev_path))
        hr_curr = cv2.imread(str(curr_path))
        hr_next = cv2.imread(str(next_path))

        if hr_curr is None:
            raise IOError(f"Could not read: {curr_path}")

        # Consistent random crop across all frames
        H, W = hr_curr.shape[:2]
        if H < self.hr_patch_size or W < self.hr_patch_size:
            new_H = max(H, self.hr_patch_size)
            new_W = max(W, self.hr_patch_size)
            hr_prev = cv2.resize(hr_prev, (new_W, new_H), interpolation=cv2.INTER_CUBIC)
            hr_curr = cv2.resize(hr_curr, (new_W, new_H), interpolation=cv2.INTER_CUBIC)
            hr_next = cv2.resize(hr_next, (new_W, new_H), interpolation=cv2.INTER_CUBIC)
            H, W = new_H, new_W

        top  = random.randint(0, H - self.hr_patch_size)
        left = random.randint(0, W - self.hr_patch_size)

        def crop(img):
            return img[top:top + self.hr_patch_size, left:left + self.hr_patch_size]

        hr_prev = crop(hr_prev)
        hr_curr = crop(hr_curr)
        hr_next = crop(hr_next)

        # Degrade each frame independently (different noise/JPEG per frame)
        lr_prev, _ = self.degradation(hr_prev)
        lr_curr, hr = self.degradation(hr_curr)
        lr_next, _ = self.degradation(hr_next)

        # Consistent augmentation across all frames
        if self.augment:
            flip = random.random() < 0.5
            rot  = random.randint(0, 3)
            def aug(a, b):
                if flip:
                    a, b = cv2.flip(a, 1), cv2.flip(b, 1)
                if rot > 0:
                    a, b = np.rot90(a, rot).copy(), np.rot90(b, rot).copy()
                return a, b
            lr_prev, _ = aug(lr_prev, lr_prev)
            lr_curr, hr = aug(lr_curr, hr)
            lr_next, _ = aug(lr_next, lr_next)

        to_t = VSRImageDataset._to_tensor
        return {
            'lr_prev': to_t(lr_prev),
            'lr':      to_t(lr_curr),
            'lr_next': to_t(lr_next),
            'hr':      to_t(hr),
        }


# ─────────────────────────────────────────────────────────────────────────────
# Dataloader factory
# ─────────────────────────────────────────────────────────────────────────────

def build_dataloader(config: dict,
                     split: str = 'train') -> DataLoader:
    """
    Build a DataLoader from train_config.yaml.

    Args:
        config: parsed YAML dict (full config or just the 'training' section)
        split:  'train' or 'val'

    Returns a DataLoader that yields dicts with 'lr', 'hr', and optionally
    'lr_prev' / 'lr_next' for video datasets.
    """
    train_cfg = config.get('training', config)
    ds_cfg    = train_cfg.get('dataset', {})
    model_cfg = config.get('model', {})

    scale      = model_cfg.get('upscale', 4)
    patch_size = train_cfg.get('patch_size', 128)
    batch_size = train_cfg.get('batch_size', 16)
    num_workers = train_cfg.get('num_workers', 4)

    deg_cfg = train_cfg.get('degradation', {})
    degradation = DegradationPipeline(
        scale=scale,
        jpeg_quality_range=tuple(deg_cfg.get('jpeg_quality_range', [50, 90])),
        noise_sigma_range=tuple(deg_cfg.get('noise_sigma_range', [5.0, 25.0])),
        apply_jpeg=deg_cfg.get('apply_jpeg', True),
        apply_noise=deg_cfg.get('apply_noise', True),
    )

    hr_dirs    = ds_cfg.get('hr_dirs', [])
    video_dirs = ds_cfg.get('video_dirs', [])

    if video_dirs:
        dataset = VSRVideoDataset(
            video_dirs=video_dirs,
            scale=scale,
            patch_size=patch_size,
            degradation=degradation,
            augment=(split == 'train'),
        )
    elif hr_dirs:
        dataset = VSRImageDataset(
            hr_dirs=hr_dirs,
            scale=scale,
            patch_size=patch_size,
            degradation=degradation,
            augment=(split == 'train'),
        )
    else:
        raise ValueError("train_config.yaml must specify dataset.hr_dirs or dataset.video_dirs")

    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=(split == 'train'),
        num_workers=num_workers,
        pin_memory=True,
        drop_last=(split == 'train'),
        persistent_workers=(num_workers > 0),
    )
