# FlashVSR Phase 1 - ASIC Algorithm Verification

This project focuses on the Phase 1 algorithm verification of **FlashVSR**, a lightweight Video Super-Resolution (VSR) model optimized for ASIC implementation. The goal is to achieve high-quality upscaling (e.g., 540p to 4K) with minimal latency and VRAM usage through innovative architectural designs and quantization.

## 🏗️ Project Overview

The project is structured into four main stages, as defined in the implementation plan:

1.  **Stage 1: Shallow Feature Extraction**
    - Uses **RepConv** (Reparameterizable Convolution) for zero-overhead inference.
    - Base channel width is fixed at $C=32$ for ASIC efficiency.
2.  **Stage 2: LCSA Backbone**
    - Implements **Locality-Constrained Sparse Attention (LCSA)**.
    - Features $8 \times 8$ window-local attention with $30\%$ sparsity (keeping only top-30% scores), reducing MACs by $70\%$.
    - Includes **Squeeze-Excitation (SE)** blocks for channel attention.
3.  **Stage 3: Temporal Fusion**
    - A lightweight 3-frame sliding window fusion ($feat_t = \alpha \cdot feat_{t-1} + \beta \cdot feat_t + \gamma \cdot feat_{t+1}$).
    - Learnable weights with minimal computational overhead.
4.  **Stage 4: Tiny Conditional Decoder**
    - A lightweight decoder ($<5M$ parameters) that avoids heavy VQGAN architectures.
    - Uses LR feature conditioning and PixelShuffle for upscaling.

## 🛠️ Key Technologies

-   **PyTorch**: Core deep learning framework.
-   **LCSA**: Custom sparse attention mechanism (supports "basic" PyTorch and "sparse_sage" Triton backends).
-   **RepConv**: Reparameterizable convolutions for efficient inference.
-   **Quantization**: Supports **PTQ** (Post-Training Quantization) and **QAT** (Quantization-Aware Training) for INT8 deployment.
-   **Einops**: Used for expressive tensor manipulations.

## 🚀 Key Commands

### Model Verification & Summary
Verify the model architecture, parameter count, and theoretical FLOPs:
```bash
python -c "
import sys; sys.path.insert(0, 'src')
from flashvsr_sr_model import FlashVSR_SR, model_summary
model = FlashVSR_SR(base_channels=32, num_lcsa_blocks=6, upscale=4)
model_summary(model)
"
```

### Training
The training process consists of two phases: FP32 training followed by QAT fine-tuning.
```bash
# Start training from scratch
python -m src.training.train --config configs/train_config.yaml

# Resume training from a checkpoint
python -m src.training.train --config configs/train_config.yaml --resume checkpoints/epoch_050.pt
```

### Quantization (PTQ)
Verify INT8 quantization quality drop:
```bash
python -m src.quantization.ptq --verify
```

### Benchmarking
Run evaluation on a test video:
```bash
python eval/benchmark.py \
  --input path/to/video.mp4 \
  --output path/to/output.mp4 \
  --scale 4 \
  --resize_factor 0.25
```

## 📂 Directory Structure

-   `src/`: Main source code.
    -   `flashvsr_sr_model.py`: Full model assembly.
    -   `attention/`: LCSA implementation.
    -   `decoder/`: Tiny Conditional Decoder.
    -   `blocks/`: RepConv and other building blocks.
    -   `training/`: Training loop, losses, and discriminator.
    -   `quantization/`: PTQ and QAT utilities.
    -   `data/`: VSR dataset loading.
-   `configs/`: Configuration files for training and verification.
-   `eval/`: Evaluation and benchmarking scripts.
-   `results/`: Directory for output artifacts (symlinked to external storage).

## 📏 Development Conventions

-   **Layout**: LCSA uses **NHWC** layout internally for efficiency; ensure proper permutations when interfacing with standard PyTorch **NCHW** layers.
-   **Efficiency**: Always prioritize low-MAC operations. Use 1x1 convolutions or simple additions where possible.
-   **Quantization**: Keep the model INT8-friendly. Avoid operations that are difficult to quantize (e.g., complex non-linearities) in the main backbone.
-   **Documentation**: Adhere to the design specifications in the project's implementation plan (referenced in `README.md`).
