"""
FlashVSR Phase 1 — Training Loop
=================================
Two-phase training:
  Phase A (FP32):  Epochs 0 → qat_start_epoch
    - Charbonnier pixel loss
    - VGG perceptual loss (weight 0.1)
    - LSGAN adversarial loss (enabled at adversarial_start_epoch)
    - Teacher distillation (enabled at distill_start_epoch, if cache available)
  Phase B (QAT):   Epochs qat_start_epoch → num_epochs
    - Same losses but model converted to QAT mode (FakeQuantize nodes inserted)
    - Lower LR (lr_g_qat)

Usage:
    python -m src.training.train --config configs/train_config.yaml
    python -m src.training.train --config configs/train_config.yaml --resume checkpoints/epoch_050.pt
"""

import argparse
import sys
import time
import json
from pathlib import Path

import torch
import torch.nn as nn
import torch.optim as optim
import yaml


def load_config(path: str) -> dict:
    with open(path) as f:
        return yaml.safe_load(f)


def build_model(cfg: dict):
    sys.path.insert(0, str(Path(__file__).parent.parent))
    from flashvsr_sr_model import FlashVSR_SR
    mc = cfg.get('model', {})
    return FlashVSR_SR(
        base_channels=mc.get('base_channels', 32),
        num_lcsa_blocks=mc.get('num_lcsa_blocks', 6),
        num_heads=mc.get('num_heads', 4),
        window_size=mc.get('window_size', 8),
        sparsity_ratio=mc.get('sparsity_ratio', 0.3),
        upscale=mc.get('upscale', 4),
    )


def build_optimizer(model: nn.Module, tc: dict) -> optim.Optimizer:
    return optim.AdamW(
        model.parameters(),
        lr=tc.get('lr_g', 2e-4),
        betas=(tc.get('beta1', 0.9), tc.get('beta2', 0.999)),
        weight_decay=tc.get('weight_decay', 1e-4),
    )


def build_scheduler(optimizer: optim.Optimizer, tc: dict):
    return optim.lr_scheduler.CosineAnnealingLR(
        optimizer,
        T_max=tc.get('num_epochs', 150),
        eta_min=tc.get('lr_min', 1e-6),
    )


def save_checkpoint(state: dict, path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(state, path)
    print(f"  [ckpt] Saved → {path}")


def load_checkpoint(path: str, model, optimizer, scheduler, disc=None, disc_optimizer=None):
    ckpt = torch.load(path, map_location='cpu')
    model.load_state_dict(ckpt['model'])
    optimizer.load_state_dict(ckpt['optimizer'])
    scheduler.load_state_dict(ckpt['scheduler'])
    if disc is not None and 'discriminator' in ckpt:
        disc.load_state_dict(ckpt['discriminator'])
    if disc_optimizer is not None and 'disc_optimizer' in ckpt:
        disc_optimizer.load_state_dict(ckpt['disc_optimizer'])
    start_epoch = ckpt.get('epoch', 0) + 1
    print(f"  [ckpt] Resumed from epoch {ckpt.get('epoch', 0)}: {path}")
    return start_epoch


def train_one_epoch(model, dataloader, optimizer, loss_fn, discriminator,
                    disc_optimizer, epoch, tc, device):
    model.train()
    if discriminator is not None:
        discriminator.train()

    lc = tc.get('loss', {})
    adv_weight   = lc.get('adversarial_weight', 0.05)
    adv_start    = lc.get('adversarial_start_epoch', 20)
    use_adversarial = (discriminator is not None) and (epoch >= adv_start)

    total_loss_g = 0.0
    total_loss_d = 0.0
    n_batches = 0
    t0 = time.perf_counter()

    for batch in dataloader:
        lr      = batch['lr'].to(device)
        hr      = batch['hr'].to(device)
        lr_prev = batch.get('lr_prev')
        lr_next = batch.get('lr_next')
        if lr_prev is not None:
            lr_prev = lr_prev.to(device)
        if lr_next is not None:
            lr_next = lr_next.to(device)

        # ── Generator forward ───────────────────────────────────────────
        use_temporal = (lr_prev is not None)
        hr_pred, _ = model.forward_single(lr, lr_prev, lr_next,
                                           use_temporal=use_temporal)

        teacher_hr = batch.get('teacher_hr')
        if teacher_hr is not None:
            teacher_hr = teacher_hr.to(device)

        loss_g = loss_fn(hr_pred, hr, teacher_hr=teacher_hr, epoch=epoch)

        if use_adversarial:
            fake_score = discriminator(hr_pred)
            loss_g_adv = 0.5 * ((fake_score - 1.0) ** 2).mean()
            loss_g = loss_g + adv_weight * loss_g_adv

        optimizer.zero_grad()
        loss_g.backward()
        nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()

        # ── Discriminator update ────────────────────────────────────────
        if use_adversarial:
            disc_optimizer.zero_grad()
            real_score = discriminator(hr.detach())
            fake_score = discriminator(hr_pred.detach())
            loss_d = (0.5 * ((real_score - 1.0) ** 2).mean() +
                      0.5 * (fake_score ** 2).mean())
            loss_d.backward()
            nn.utils.clip_grad_norm_(discriminator.parameters(), max_norm=1.0)
            disc_optimizer.step()
            total_loss_d += loss_d.item()

        total_loss_g += loss_g.item()
        n_batches += 1

    elapsed = time.perf_counter() - t0
    return {
        'loss_g': total_loss_g / max(n_batches, 1),
        'loss_d': total_loss_d / max(n_batches, 1),
        'time_s': elapsed,
    }


def main():
    parser = argparse.ArgumentParser(description='FlashVSR Phase 1 Training')
    parser.add_argument('--config', default='configs/train_config.yaml')
    parser.add_argument('--resume', default=None, help='Checkpoint path to resume from')
    parser.add_argument('--device', default=None)
    args = parser.parse_args()

    cfg = load_config(args.config)
    tc  = cfg.get('training', {})
    qc  = cfg.get('quantization', {})

    device = args.device or cfg.get('experiment', {}).get('device', 'cuda')
    device = device if torch.cuda.is_available() else 'cpu'

    seed = cfg.get('experiment', {}).get('seed', 42)
    torch.manual_seed(seed)

    # ── Model ───────────────────────────────────────────────────────────
    model = build_model(cfg).to(device)
    print(f"Model parameters: {sum(p.numel() for p in model.parameters() if p.requires_grad):,}")

    # ── Losses ──────────────────────────────────────────────────────────
    sys.path.insert(0, str(Path(__file__).parent))
    from losses import TotalLoss
    from discriminator import PatchDiscriminator

    loss_fn = TotalLoss(tc.get('loss', {}), device=device)

    # ── Discriminator ───────────────────────────────────────────────────
    discriminator = PatchDiscriminator().to(device)
    disc_optimizer = optim.Adam(
        discriminator.parameters(),
        lr=tc.get('lr_d', 1e-4),
        betas=(0.9, 0.999),
    )

    # ── Optimizers / Scheduler ──────────────────────────────────────────
    optimizer = build_optimizer(model, tc)
    scheduler = build_scheduler(optimizer, tc)

    # ── Dataloader ──────────────────────────────────────────────────────
    sys.path.insert(0, str(Path(__file__).parent.parent))
    from data.vsr_dataset import build_dataloader
    dataloader = build_dataloader(cfg, split='train')

    # ── Resume ──────────────────────────────────────────────────────────
    start_epoch = 0
    if args.resume:
        start_epoch = load_checkpoint(
            args.resume, model, optimizer, scheduler,
            discriminator, disc_optimizer)

    # ── Output dir ──────────────────────────────────────────────────────
    ckpt_dir = Path(tc.get('checkpoint_dir', 'checkpoints'))
    log_file = ckpt_dir / 'train_log.jsonl'
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    num_epochs     = tc.get('num_epochs', 150)
    qat_start      = qc.get('qat_start_epoch', tc.get('qat_start_epoch', 100))
    save_every     = tc.get('save_every_n_epochs', 10)
    in_qat_phase   = False

    print(f"\n{'='*60}")
    print(f" FlashVSR Phase 1 Training")
    print(f" Epochs: {start_epoch} → {num_epochs}  |  QAT starts at: {qat_start}")
    print(f" Device: {device}  |  Batch: {tc.get('batch_size',16)}")
    print(f"{'='*60}\n")

    for epoch in range(start_epoch, num_epochs):

        # ── Enter QAT phase ─────────────────────────────────────────────
        if epoch == qat_start and not in_qat_phase and qc.get('mode', 'qat') == 'qat':
            from quantization.qat import prepare_qat
            prepare_qat(model)
            # Lower LR for QAT fine-tuning
            for pg in optimizer.param_groups:
                pg['lr'] = tc.get('lr_g_qat', 5e-5)
            in_qat_phase = True
            print(f"[QAT] Switched to quantization-aware training at epoch {epoch}")

        # ── Train one epoch ─────────────────────────────────────────────
        stats = train_one_epoch(
            model, dataloader, optimizer, loss_fn,
            discriminator, disc_optimizer, epoch, tc, device)

        scheduler.step()

        print(f"Epoch {epoch:04d}/{num_epochs}  "
              f"loss_g={stats['loss_g']:.4f}  "
              f"loss_d={stats['loss_d']:.4f}  "
              f"lr={optimizer.param_groups[0]['lr']:.2e}  "
              f"time={stats['time_s']:.1f}s"
              f"{'  [QAT]' if in_qat_phase else ''}")

        # ── Log ─────────────────────────────────────────────────────────
        log_entry = {'epoch': epoch, 'qat': in_qat_phase, **stats}
        with open(log_file, 'a') as f:
            f.write(json.dumps(log_entry) + '\n')

        # ── Checkpoint ──────────────────────────────────────────────────
        if (epoch + 1) % save_every == 0 or epoch == num_epochs - 1:
            ckpt_state = {
                'epoch': epoch,
                'model': model.state_dict(),
                'optimizer': optimizer.state_dict(),
                'scheduler': scheduler.state_dict(),
                'discriminator': discriminator.state_dict(),
                'disc_optimizer': disc_optimizer.state_dict(),
                'config': cfg,
                'qat': in_qat_phase,
            }
            save_checkpoint(ckpt_state, ckpt_dir / f'epoch_{epoch:04d}.pt')

    # ── Final INT8 export ────────────────────────────────────────────────
    if in_qat_phase:
        from quantization.qat import convert_to_int8, export_scales
        scales_path = Path(qc.get('scales_output', 'output/scales.yaml'))
        export_scales(model, scales_path)
        convert_to_int8(model)
        save_checkpoint({'epoch': num_epochs - 1, 'model': model.state_dict()},
                        ckpt_dir / 'model_int8.pt')
        print(f"\n[QAT] INT8 model saved. Scales → {scales_path}")

    print("\nTraining complete.")


if __name__ == '__main__':
    main()
