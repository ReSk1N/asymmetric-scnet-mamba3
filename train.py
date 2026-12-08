"""Colab-ready training script for AsymmetricSCNet6 (6-stem source separation).

Examples:
  1. Zero-data synthetic smoke training on Colab:
     python train.py --synthetic --preset tiny --epochs 2 --batch-size 2 --segment-seconds 2.0

  2. Real training on pre-packed MoisesDB with Google Drive checkpoints:
     python train.py \
         --data-dir /content/moisesdb_6stem \
         --checkpoint-dir /content/drive/MyDrive/scnet_runs/run1 \
         --preset default \
         --epochs 100 \
         --batch-size 4 \
         --grad-accum 2 \
         --segment-seconds 4.0 \
         --resume
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path
from typing import Dict, List, Optional

import torch
from torch.utils.data import DataLoader

from src.constants import SAMPLE_RATE, STEM_NAMES
from src.dataset import PrepackedSixStemDataset, SyntheticSixStemDataset
from src.layers import HAS_MAMBA3_KERNEL
from src.loss import SixStemLoss
from src.metrics import compute_sdr_per_stem
from src.model import build_model


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Train AsymmetricSCNet6 for 6-stem music source separation.")

    # Data
    p.add_argument("--data-dir", type=str, default=None, help="Pre-packed 6-stem dataset directory.")
    p.add_argument("--synthetic", action="store_true", help="Use SyntheticSixStemDataset (smoke training).")
    p.add_argument("--segment-seconds", type=float, default=4.0)
    p.add_argument("--samples-per-epoch", type=int, default=None)
    p.add_argument("--val-samples", type=int, default=None)
    p.add_argument("--no-donor-aug", action="store_true", help="Disable missing guitar/piano donor remix.")
    p.add_argument("--num-workers", type=int, default=2)

    # Model
    p.add_argument("--preset", type=str, default="default", choices=["default", "small", "tiny"])
    p.add_argument("--spectral-type", type=str, default="rope_attn", choices=["rope_attn", "mamba3", "bilstm"])
    p.add_argument("--temporal-type", type=str, default="mamba3", choices=["rope_attn", "mamba3", "bilstm"])
    p.add_argument("--num-layers", type=int, default=None)
    p.add_argument("--dropout", type=float, default=0.0)

    # Optimization
    p.add_argument("--epochs", type=int, default=50)
    p.add_argument("--batch-size", type=int, default=2)
    p.add_argument("--grad-accum", type=int, default=1)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--min-lr", type=float, default=1e-5)
    p.add_argument("--warmup-epochs", type=int, default=3)
    p.add_argument("--weight-decay", type=float, default=1e-2)
    p.add_argument("--grad-clip", type=float, default=1.0)
    p.add_argument("--amp", type=str, default="auto", choices=["auto", "bf16", "fp16", "none"])
    p.add_argument("--seed", type=int, default=42)

    # Loss weights
    p.add_argument("--sdr-weight", type=float, default=0.1, help="Weight on negative MDX-2021 SDR loss (dB).")
    p.add_argument("--mstft-weight", type=float, default=1.0, help="Weight on auraloss 0.4.0 default M-STFT loss.")
    p.add_argument("--mix-weight", type=float, default=0.0, help="Optional weight on mixture consistency L1 loss.")

    # Checkpointing & logging
    p.add_argument("--checkpoint-dir", type=str, default="checkpoints")
    p.add_argument("--resume", action="store_true", help="Resume from <checkpoint-dir>/latest.pt if present.")
    p.add_argument("--log-every", type=int, default=10)
    return p.parse_args()


def resolve_amp(amp_arg: str, device: torch.device) -> tuple[bool, torch.dtype]:
    if device.type != "cuda" or amp_arg == "none":
        return False, torch.float32
    if amp_arg == "bf16":
        return True, torch.bfloat16
    if amp_arg == "fp16":
        return True, torch.float16
    if torch.cuda.get_device_capability(device)[0] >= 8 and torch.cuda.is_bf16_supported():
        return True, torch.bfloat16
    return True, torch.float16


def lr_for_epoch(epoch: int, total_epochs: int, warmup_epochs: int, base_lr: float, min_lr: float) -> float:
    if warmup_epochs > 0 and epoch < warmup_epochs:
        return base_lr * float(epoch + 1) / float(warmup_epochs)
    denom = max(1, total_epochs - warmup_epochs)
    progress = min(1.0, max(0.0, float(epoch - warmup_epochs) / float(denom)))
    cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
    return min_lr + (base_lr - min_lr) * cosine


def set_lr(optimizer: torch.optim.Optimizer, lr: float) -> None:
    for group in optimizer.param_groups:
        group["lr"] = lr


def train_one_epoch(
    model: torch.nn.Module,
    criterion: SixStemLoss,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    scaler: torch.amp.GradScaler,
    device: torch.device,
    use_amp: bool,
    amp_dtype: torch.dtype,
    grad_accum: int,
    grad_clip: float,
    log_every: int,
    epoch: int,
) -> Dict[str, float]:
    model.train()
    optimizer.zero_grad(set_to_none=True)

    totals = {"loss": 0.0, "sdr_loss": 0.0, "mstft_loss": 0.0, "mix_loss": 0.0}
    n_batches = 0
    t0 = time.perf_counter()

    for step, (mixture, targets) in enumerate(loader, start=1):
        mixture = mixture.to(device, non_blocking=True)
        targets = targets.to(device, non_blocking=True)

        with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
            pred = model(mixture)
            loss, parts = criterion(pred, targets, return_components=True)
            scaled_loss = loss / float(grad_accum)

        scaler.scale(scaled_loss).backward()

        if step % grad_accum == 0 or step == len(loader):
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            scaler.step(optimizer)
            scaler.update()
            optimizer.zero_grad(set_to_none=True)

        for k in totals:
            totals[k] += parts[k]
        n_batches += 1

        if step % log_every == 0 or step == len(loader):
            dt = time.perf_counter() - t0
            print(
                f"  [epoch {epoch:03d} | step {step:04d}/{len(loader):04d}] "
                f"loss={totals['loss'] / n_batches:.4f} "
                f"(sdr={totals['sdr_loss'] / n_batches:.4f} dB, "
                f"mstft={totals['mstft_loss'] / n_batches:.4f}) "
                f"[{dt:.1f}s]"
            )

    return {k: v / max(1, n_batches) for k, v in totals.items()}


@torch.no_grad()
def validate(
    model: torch.nn.Module,
    criterion: SixStemLoss,
    loader: DataLoader,
    device: torch.device,
    use_amp: bool,
    amp_dtype: torch.dtype,
) -> Dict[str, object]:
    model.eval()
    total_loss = 0.0
    n_batches = 0
    sdr_accum: Dict[str, List[float]] = {name: [] for name in STEM_NAMES}

    for mixture, targets in loader:
        mixture = mixture.to(device, non_blocking=True)
        targets = targets.to(device, non_blocking=True)

        with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
            pred = model(mixture)
            loss = criterion(pred, targets)

        total_loss += float(loss.item())
        n_batches += 1
        batch_sdr = compute_sdr_per_stem(pred, targets)
        for stem, val in batch_sdr.items():
            if val is not None:
                sdr_accum[stem].append(val)

    stem_sdrs: Dict[str, Optional[float]] = {
        stem: (round(sum(vals) / len(vals), 3) if vals else None)
        for stem, vals in sdr_accum.items()
    }
    valid_sdrs = [v for v in stem_sdrs.values() if v is not None]
    mean_sdr = round(sum(valid_sdrs) / len(valid_sdrs), 3) if valid_sdrs else None

    return {
        "val_loss": total_loss / max(1, n_batches),
        "val_mean_sdr": mean_sdr,
        "val_stem_sdr": stem_sdrs,
    }


def main() -> None:
    args = parse_args()
    if not args.synthetic and not args.data_dir:
        raise SystemExit("Pass either --data-dir <packed_dataset> or --synthetic for a smoke run.")

    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp, amp_dtype = resolve_amp(args.amp, device)

    print(
        f"Device: {device} | AMP: {amp_dtype if use_amp else 'fp32'} | "
        f"Mamba-3: {'mamba_ssm Triton' if HAS_MAMBA3_KERNEL else 'PyTorch Ref'}"
    )

    if args.synthetic:
        train_ds = SyntheticSixStemDataset(
            num_samples=args.samples_per_epoch or 16,
            segment_seconds=args.segment_seconds,
            sample_rate=SAMPLE_RATE,
            seed=args.seed,
        )
        val_ds = SyntheticSixStemDataset(
            num_samples=args.val_samples or 8,
            segment_seconds=args.segment_seconds,
            sample_rate=SAMPLE_RATE,
            seed=args.seed + 10000,
        )
    else:
        train_ds = PrepackedSixStemDataset(
            data_dir=args.data_dir,
            split="train",
            segment_seconds=args.segment_seconds,
            samples_per_epoch=args.samples_per_epoch,
            augment=True,
            augment_missing_gp=(not args.no_donor_aug),
            seed=args.seed,
        )
        val_ds = PrepackedSixStemDataset(
            data_dir=args.data_dir,
            split="val",
            segment_seconds=args.segment_seconds,
            samples_per_epoch=args.val_samples,
            augment=False,
            augment_missing_gp=False,
            seed=args.seed + 10000,
        )

    pin_mem = device.type == "cuda"
    train_loader = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=pin_mem,
        drop_last=False,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=pin_mem,
        drop_last=False,
    )

    model = build_model(
        preset=args.preset,
        spectral_type=args.spectral_type,
        temporal_type=args.temporal_type,
        num_layers=args.num_layers,
        dropout=args.dropout,
    ).to(device)
    n_params = sum(p.numel() for p in model.parameters()) / 1e6
    print(f"Model: AsymmetricSCNet6 ({args.preset}, {args.spectral_type} x {args.temporal_type}) | {n_params:.2f}M params")

    criterion = SixStemLoss(
        sdr_weight=args.sdr_weight,
        mstft_weight=args.mstft_weight,
        mix_consistency_weight=args.mix_weight,
    ).to(device)
    optimizer = torch.optim.AdamW(model.configure_param_groups(weight_decay=args.weight_decay), lr=args.lr)
    scaler = torch.amp.GradScaler("cuda", enabled=(use_amp and amp_dtype == torch.float16))

    ckpt_dir = Path(args.checkpoint_dir)
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    latest_path = ckpt_dir / "latest.pt"
    best_path = ckpt_dir / "best.pt"
    history_path = ckpt_dir / "metrics.jsonl"

    start_epoch = 0
    best_val_loss = float("inf")
    if args.resume and latest_path.is_file():
        ckpt = torch.load(latest_path, map_location=device, weights_only=False)
        model.load_state_dict(ckpt["model"])
        optimizer.load_state_dict(ckpt["optimizer"])
        if "scaler" in ckpt:
            scaler.load_state_dict(ckpt["scaler"])
        start_epoch = int(ckpt["epoch"]) + 1
        best_val_loss = float(ckpt.get("best_val_loss", float("inf")))
        print(f"Resumed from {latest_path} at epoch {start_epoch} (best_val_loss={best_val_loss:.4f})")

    for epoch in range(start_epoch, args.epochs):
        lr = lr_for_epoch(epoch, args.epochs, args.warmup_epochs, args.lr, args.min_lr)
        set_lr(optimizer, lr)
        print(f"\n=== Epoch {epoch + 1}/{args.epochs} (lr={lr:.2e}) ===")

        train_metrics = train_one_epoch(
            model=model,
            criterion=criterion,
            loader=train_loader,
            optimizer=optimizer,
            scaler=scaler,
            device=device,
            use_amp=use_amp,
            amp_dtype=amp_dtype,
            grad_accum=args.grad_accum,
            grad_clip=args.grad_clip,
            log_every=args.log_every,
            epoch=epoch + 1,
        )
        val_metrics = validate(
            model=model,
            criterion=criterion,
            loader=val_loader,
            device=device,
            use_amp=use_amp,
            amp_dtype=amp_dtype,
        )

        val_loss = float(val_metrics["val_loss"])
        print(
            f"  [val] loss={val_loss:.4f} | mean_sdr={val_metrics['val_mean_sdr']} dB | "
            f"stems={val_metrics['val_stem_sdr']}"
        )

        record = {
            "epoch": epoch + 1,
            "lr": lr,
            **{f"train_{k}": v for k, v in train_metrics.items()},
            **val_metrics,
        }
        with history_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(record) + "\n")

        state = {
            "epoch": epoch,
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "scaler": scaler.state_dict(),
            "best_val_loss": min(best_val_loss, val_loss),
            "args": vars(args),
        }
        torch.save(state, latest_path)
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            torch.save(state, best_path)
            print(f"  [ckpt] saved new best -> {best_path} (val_loss={best_val_loss:.4f})")

    print(f"\nTraining complete. Checkpoints saved in {ckpt_dir}")


if __name__ == "__main__":
    main()
