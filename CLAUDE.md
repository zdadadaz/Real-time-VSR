# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

FlashVSR-Phase1 is an **ASIC algorithm verification** project for a hardware-efficient video super-resolution (VSR) model (CVPR 2026). The goal is to verify quality-speed trade-offs before ASIC tape-out, not to train a model from scratch.

**Phase 1 success criteria:**
- Parameters < 5M
- Latency ~10ms/frame (540p → 4K on target hardware)
- Quality drop vs D³SR < 0.5dB PSNR
- INT8 quality drop < 0.2dB
- VRAM < 10GB on RTX 4090

## Common Commands

```bash
# Test forward pass
python -c "
import sys; sys.path.insert(0, 'src')
from flashvsr_sr_model import FlashVSR_SR, model_summary, count_parameters
model = FlashVSR_SR(base_channels=32, num_lcsa_blocks=6, upscale=4)
model_summary(model)
import torch
model = model.cuda()
x = torch.randn(1, 3, 540, 960).cuda()
hr, _ = model.forward_single(x, None, None)
print(f'Output: {hr.shape}')
"

# INT8 PTQ verification
python -m src.quantization.ptq --verify

# Full benchmark (PSNR/SSIM/LPIPS + latency + VRAM)
python eval/benchmark.py \
  --input ~/JCC/data/DRSR/org/dream_hd_boat.mp4 \
  --output ~/Dropbox/Daily/flashvsr_sr_output.mp4 \
  --scale 4 \
  --resize_factor 0.25
```

Primary config: `configs/phase1_config.yaml` — controls model dimensions, attention backend, quantization, and benchmark paths.

## Architecture: 4-Stage Pipeline

```
LR Input [B,3,H,W]
    ↓
Stage 1: ShallowFeatureExtractor     (src/flashvsr_sr_model.py)
    Single RepConv 3×3 → [B,32,H,W] shallow features (saved for Stage 4)
    ↓
Stage 2: LCSA Backbone × 6 blocks    (src/attention/lcsa.py, src/blocks/repconv.py)
    Each block: LayerNorm → LCSA → SE (MetaBlock) → RepConv + residuals
    Output: [B,320,H,W] latent features
    ↓
Stage 3: TemporalFusion              (src/flashvsr_sr_model.py)
    Learnable weighted sum: α·feat_{t-1} + β·feat_t + γ·feat_{t+1}
    3-frame sliding window, caches previous frame features
    ↓
Stage 4: TinyConditionalDecoder      (src/decoder/tcdecoder.py)
    Conditioned on Stage 1 shallow features (32ch)
    Two PixelShuffle ×2 steps → ×4 upscale total → HR output
```

## Key Components

### RepConv (`src/blocks/repconv.py`)
Multi-branch convolution for training (3×3 + 1×1 + identity), folds into a single 3×3 at inference via `reparameterize()`. Critical for ASIC: zero inference overhead. Call `model.reparameterize()` before benchmarking.

### LCSA — Locality-Constrained Sparse Attention (`src/attention/lcsa.py`)
Window-local attention (8×8 windows) + top-30% sparsification → ~70% MAC reduction vs full attention. Two backends selectable in config:
- `"basic"` — pure PyTorch (default, always works)
- `"sparse_sage"` — Triton-accelerated (requires Triton install)

### INT8 PTQ (`src/quantization/ptq.py`)
Post-training quantization simulation. Per-channel for weights, per-tensor for activations. Must maintain < 0.2dB PSNR drop vs FP32 baseline. The `--verify` flag runs the validation check.

### TinyConditionalDecoder (`src/decoder/tcdecoder.py`)
Replaces VQGAN (~100M params) with a lightweight conditional decoder. Uses PixelShuffle (MAC-efficient) for upsampling. Conditioned on shallow features rather than a codebook.

## Dependencies

No `requirements.txt` exists. Expected environment:
- PyTorch with CUDA
- NumPy, OpenCV (`cv2`), PyYAML

Imports from `src/` require `sys.path.insert(0, 'src')` or running from the project root with `-m src.module` notation.
