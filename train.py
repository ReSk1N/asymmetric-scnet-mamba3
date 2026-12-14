"""Optimized Colab-ready training script for AsymmetricSCNet6 (6-stem separation).

Key features:
  - Active-segment sampling + guaranteed-active G/P donor remix + cross-track remix
  - Official Mamba-3 Triton kernel support (with PyTorch fallback)
  - Exact MDX 2021 SDR loss + official `auraloss==0.4.0` default M-STFT loss
  - Step-level linear warmup + cosine annealing LR schedule
  - Exponential Moving Average (EMA) weights (`--ema-decay 0.999`) for validation/eval
  - AMP (`bfloat16` on L4/A100 + TF32 Tensor Cores, `float16` on T4)
  - Google Drive checkpointing (`latest.pt`, `best.pt` by MDX-2021 SDR, `best_loss.pt`)
"""

from __future__ import annotations

import argparse
import json
import math
import os
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import torch
from torch.utils.data import DataLoader

from src.constants import SAMPLE_RATE, STEM_NAMES
from src.dataset import PrepackedSixStemDataset, SyntheticSixStemDataset
from src.ema import ModelEMA
from src.layers import HAS_MAMBA3_KERNEL
from src.loss import SixStemLoss
from src.metrics import (
    ACCEPTANCE_ACTIVE_RMS,
    ACTIVE_MS_THRESHOLD,
    MDX2021_EPS,
    acceptance_mstft_parts,
    acceptance_report,
    acceptance_selection_key,
)
from src.model import build_model


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Train AsymmetricSCNet6 for 6-stem music source separation.")

    # Data & augmentations
    p.add_argument("--data-dir", type=str, default=None, help="Pre-packed 6-stem dataset directory.")
    p.add_argument("--synthetic", action="store_true", help="Use SyntheticSixStemDataset (smoke training).")
    p.add_argument("--segment-seconds", type=float, default=6.0, help="Audio chunk length in seconds.")
    p.add_argument("--samples-per-epoch", type=int, default=384, help="Training chunks per epoch (default: 2x 192 tracks).")
    p.add_argument("--val-samples", type=int, default=96, help="Validation chunks (default: 4x 24 val tracks).")
    p.add_argument("--no-donor-aug", action="store_true", help="Disable missing-stem donor remix.")
    p.add_argument("--donor-stems", type=str, default="guitar,piano", help="Comma-separated stems eligible for missing-stem donor injection (e.g. guitar,piano,other).")
    p.add_argument("--donor-prob", type=float, default=0.85, help="Probability of injecting donor stem when silent.")
    p.add_argument("--other-donor-prob", type=float, default=None, help="Optional override donor probability for 'other' stem.")
    p.add_argument("--remix-prob", type=float, default=0.25, help="Probability of cross-track stem remixing.")
    p.add_argument("--full-remix-prob", type=float, default=0.0, help="Probability of full 6-stem combinatorial remix across independent songs.")
    p.add_argument("--pitch-speed-prob", type=float, default=0.0, help="Probability of coupled +-semitones/speed resampling.")
    p.add_argument("--max-semitones", type=float, default=2.0, help="Max +-semitone shift for pitch/speed resampling.")
    p.add_argument("--eq-prob", type=float, default=0.0, help="Probability of random per-stem tonal EQ tilt augmentation.")
    p.add_argument("--eq-max-db", type=float, default=4.0, help="Max +-dB tonal EQ tilt for --eq-prob.")
    p.add_argument("--weak-stem-prob", type=float, default=0.0, help="Probability of sampling an audited active weak-stem (other/guitar/piano) window.")
    p.add_argument("--no-reject-silent", action="store_true", help="Disable active-segment silence rejection.")
    p.add_argument("--num-workers", type=int, default=None, help="DataLoader workers (auto-tuned if omitted).")

    # Model
    p.add_argument("--preset", type=str, default="default", choices=["large", "default", "small", "tiny"])
    p.add_argument("--spectral-type", type=str, default="rope_attn", choices=["rope_attn", "mamba3", "bilstm"])
    p.add_argument("--temporal-type", type=str, default="mamba3", choices=["rope_attn", "mamba3", "bilstm"])
    p.add_argument("--num-layers", type=int, default=None)
    p.add_argument("--dropout", type=float, default=0.0)
    p.add_argument("--complex-mask", action="store_true", help="Use gated complex ratio mask output head (recommended for <1.3 M-STFT).")
    p.add_argument("--grad-checkpoint", action="store_true", help="Force activation checkpointing in BiMamba3Block.")

    # Optimization & EMA
    p.add_argument("--epochs", type=int, default=150)
    p.add_argument("--batch-size", type=int, default=4)
    p.add_argument("--grad-accum", type=int, default=2)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--min-lr", type=float, default=1e-5)
    p.add_argument("--warmup-epochs", type=int, default=5)
    p.add_argument("--weight-decay", type=float, default=1e-2)
    p.add_argument("--grad-clip", type=float, default=1.0)
    p.add_argument("--ema-decay", type=float, default=0.999, help="EMA decay (set <= 0 to disable EMA).")
    p.add_argument("--amp", type=str, default="auto", choices=["auto", "bf16", "fp16", "none"])
    p.add_argument("--seed", type=int, default=42)

    # Loss weights
    p.add_argument("--sdr-weight", type=float, default=0.1, help="Weight on negative MDX-2021 SDR loss (dB).")
    p.add_argument("--mstft-weight", type=float, default=1.0, help="Weight on auraloss 0.4.0 default M-STFT loss.")
    p.add_argument("--acc-mstft-weight", type=float, default=0.0, help="Weight on direct bs-roformer-sw_v2 acceptance M-STFT loss.")
    p.add_argument("--acc-log-weight", type=float, default=1.0, help="Weight on log_magnitude inside acceptance M-STFT loss.")
    p.add_argument("--mix-weight", type=float, default=0.0, help="Optional weight on soft mixture consistency loss.")
    p.add_argument("--sdr-guard-weight", type=float, default=0.0, help="Weight on weak-stem dB hinge guard ReLU(margin - SDR).")
    p.add_argument("--sdr-margin-db", type=float, default=6.0, help="Target SDR margin (dB) for sdr_guard.")
    p.add_argument("--complex-weight", type=float, default=0.0, help="Weight on stereo normalized complex STFT L1 loss.")
    p.add_argument("--low-energy-weight", type=float, default=0.0, help="Weight on quiet-bin log over-prediction penalty.")
    p.add_argument("--stem-excess-weight", type=float, default=0.0, help="Weight on mean & worst-stem M-STFT excess penalty.")
    p.add_argument("--stem-mstft-target", type=float, default=1.25, help="Per-stem M-STFT target for stem excess penalty.")
    p.add_argument("--stem-weights", type=str, default="1.0,1.0,1.0,1.4,1.4,1.0", help="6 comma-separated stem loss weights in V,D,B,G,P,O order.")

    # Checkpointing & logging
    p.add_argument("--checkpoint-dir", type=str, default="checkpoints")
    p.add_argument("--resume", action="store_true", help="Resume from <checkpoint-dir>/latest.pt if present.")
    p.add_argument("--init-checkpoint", type=str, default=None, help="Warm-start weights from a prior checkpoint (ignored if --resume loads latest.pt).")
    p.add_argument("--swa-last", type=int, default=0, help="Average EMA weights across the last N epochs and save swa_last<N>.pt.")
    p.add_argument("--log-every", type=int, default=10)
    return p.parse_args()


def resolve_amp(amp_arg: str, device: torch.device) -> Tuple[bool, torch.dtype]:
    if device.type != "cuda" or amp_arg == "none":
        return False, torch.float32
    if amp_arg == "bf16":
        return True, torch.bfloat16
    if amp_arg == "fp16":
        return True, torch.float16
    if torch.cuda.get_device_capability(device)[0] >= 8 and torch.cuda.is_bf16_supported():
        return True, torch.bfloat16
    return True, torch.float16


def lr_for_step(
    global_step: int,
    total_steps: int,
    warmup_steps: int,
    base_lr: float,
    min_lr: float,
) -> float:
    """Step-level linear warmup followed by cosine decay."""
    if warmup_steps > 0 and global_step < warmup_steps:
        return base_lr * float(global_step + 1) / float(warmup_steps)
    denom = max(1, total_steps - warmup_steps)
    progress = min(1.0, max(0.0, float(global_step - warmup_steps) / float(denom)))
    cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
    return min_lr + (base_lr - min_lr) * cosine


def set_lr(optimizer: torch.optim.Optimizer, lr: float) -> None:
    for group in optimizer.param_groups:
        group["lr"] = lr


def train_one_epoch(
    model: torch.nn.Module,
    ema: Optional[ModelEMA],
    criterion: SixStemLoss,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    scaler: torch.amp.GradScaler,
    device: torch.device,
    use_amp: bool,
    amp_dtype: torch.dtype,
    grad_accum: int,
    grad_clip: float,
    global_step: int,
    total_opt_steps: int,
    warmup_steps: int,
    base_lr: float,
    min_lr: float,
    log_every: int,
    epoch: int,
) -> Tuple[Dict[str, float], int, float]:
    model.train()
    optimizer.zero_grad(set_to_none=True)

    totals = {
        "loss": 0.0,
        "sdr_loss": 0.0,
        "mstft_loss": 0.0,
        "acc_mstft_loss": 0.0,
        "mix_loss": 0.0,
        "sdr_guard": 0.0,
        "complex_loss": 0.0,
        "low_energy_over": 0.0,
        "excess_mean": 0.0,
        "excess_max": 0.0,
    }
    n_batches = 0
    cur_lr = lr_for_step(global_step, total_opt_steps, warmup_steps, base_lr, min_lr)
    last_grad_norm = 0.0
    t0 = time.perf_counter()

    for step, (mixture, targets) in enumerate(loader, start=1):
        mixture = mixture.to(device, non_blocking=True)
        targets = targets.to(device, non_blocking=True)

        # Handle smaller final accumulation window cleanly if loader length isn't divisible by grad_accum
        rem_in_epoch = len(loader) - ((step - 1) // grad_accum) * grad_accum
        eff_accum = min(grad_accum, rem_in_epoch)

        with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
            pred = model(mixture)
            loss, parts = criterion(pred, targets, return_components=True)
            scaled_loss = loss / float(eff_accum)

        scaler.scale(scaled_loss).backward()

        if step % grad_accum == 0 or step == len(loader):
            cur_lr = lr_for_step(global_step, total_opt_steps, warmup_steps, base_lr, min_lr)
            set_lr(optimizer, cur_lr)

            scaler.unscale_(optimizer)
            gnorm = torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            last_grad_norm = float(gnorm.detach().item()) if torch.isfinite(gnorm) else float("nan")

            scaler.step(optimizer)
            scaler.update()
            optimizer.zero_grad(set_to_none=True)

            if ema is not None:
                ema.update(model)
            global_step += 1

        for k in totals:
            totals[k] += parts[k]
        n_batches += 1

        if step % log_every == 0 or step == len(loader):
            dt = time.perf_counter() - t0
            extras: List[str] = []
            if criterion.acc_mstft_weight > 0.0:
                extras.append(f"acc={totals['acc_mstft_loss'] / n_batches:.4f}")
            if criterion.mix_consistency_weight > 0.0:
                extras.append(f"mix={totals['mix_loss'] / n_batches:.4f}")
            if criterion.sdr_guard_weight > 0.0:
                extras.append(f"grd={totals['sdr_guard'] / n_batches:.3f}")
            if criterion.complex_weight > 0.0:
                extras.append(f"cplx={totals['complex_loss'] / n_batches:.4f}")
            if criterion.low_energy_over_weight > 0.0:
                extras.append(f"low={totals['low_energy_over'] / n_batches:.4f}")
            if criterion.stem_excess_mean_weight > 0.0 or criterion.stem_excess_max_weight > 0.0:
                extras.append(f"exc={totals['excess_max'] / n_batches:.4f}")
            extra_str = (", " + ", ".join(extras)) if extras else ""
            print(
                f"  [epoch {epoch:03d} | step {step:04d}/{len(loader):04d}] "
                f"loss={totals['loss'] / n_batches:.4f} "
                f"(sdr={totals['sdr_loss'] / n_batches:.3f} dB, "
                f"mstft={totals['mstft_loss'] / n_batches:.4f}{extra_str}) "
                f"lr={cur_lr:.2e} gnorm={last_grad_norm:.2f} [{dt:.1f}s]"
            )

    metrics = {k: v / max(1, n_batches) for k, v in totals.items()}
    return metrics, global_step, cur_lr


@torch.no_grad()
def validate(
    eval_model: torch.nn.Module,
    criterion: SixStemLoss,
    loader: DataLoader,
    device: torch.device,
    use_amp: bool,
    amp_dtype: torch.dtype,
) -> Dict[str, object]:
    """Validate loss and song-level MDX 2021 SDR (aggregating chunks per validation track)."""
    eval_model.eval()
    total_loss = 0.0
    n_batches = 0

    ds = loader.dataset
    n_tracks = len(ds.tracks) if hasattr(ds, "tracks") else len(ds)
    n_stems = len(STEM_NAMES)
    song_ref_energy = torch.zeros((n_tracks, n_stems), dtype=torch.float64)
    song_err_energy = torch.zeros((n_tracks, n_stems), dtype=torch.float64)
    song_num_elems = torch.zeros((n_tracks,), dtype=torch.float64)
    stem_mstft_sums = [0.0] * n_stems
    stem_mstft_counts = [0] * n_stems

    sample_offset = 0
    for mixture, targets in loader:
        bsz = mixture.shape[0]
        elems_per_stem = targets.shape[-2] * targets.shape[-1]
        mixture = mixture.to(device, non_blocking=True)
        targets = targets.to(device, non_blocking=True)

        with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
            pred = eval_model(mixture)
            loss = criterion(pred, targets)

        total_loss += float(loss.item())
        n_batches += 1

        p_f = pred.detach().float()
        t_f = targets.detach().float()
        ref_e = t_f.pow(2).sum(dim=(-2, -1)).double().cpu()  # [B, K]
        err_e = (t_f - p_f).pow(2).sum(dim=(-2, -1)).double().cpu()  # [B, K]

        chunk_rms = t_f.pow(2).mean(dim=(-2, -1)).sqrt()  # [B, K]
        mstft_active = chunk_rms >= ACCEPTANCE_ACTIVE_RMS
        if bool(mstft_active.any()):
            active_mstfts = acceptance_mstft_parts(t_f[mstft_active], p_f[mstft_active])["mstft"].cpu()
            active_coords = mstft_active.nonzero(as_tuple=False).cpu()
            for val_m, coord in zip(active_mstfts.tolist(), active_coords.tolist()):
                k = int(coord[1])
                stem_mstft_sums[k] += float(val_m)
                stem_mstft_counts[k] += 1

        for b in range(bsz):
            t_idx = (sample_offset + b) % n_tracks
            song_ref_energy[t_idx] += ref_e[b]
            song_err_energy[t_idx] += err_e[b]
            song_num_elems[t_idx] += float(elems_per_stem)
        sample_offset += bsz

    stem_sdrs: Dict[str, Optional[float]] = {}
    for k, stem in enumerate(STEM_NAMES):
        vals: List[float] = []
        for t_idx in range(n_tracks):
            if song_num_elems[t_idx] <= 0:
                continue
            mean_ms = float(song_ref_energy[t_idx, k] / song_num_elems[t_idx])
            if mean_ms <= ACTIVE_MS_THRESHOLD:
                continue
            sdr_db = 10.0 * math.log10(
                (float(song_ref_energy[t_idx, k]) + MDX2021_EPS)
                / (float(song_err_energy[t_idx, k]) + MDX2021_EPS)
            )
            vals.append(sdr_db)
        stem_sdrs[stem] = round(sum(vals) / len(vals), 3) if vals else None

    valid_sdrs = [v for v in stem_sdrs.values() if v is not None]
    mean_sdr = round(sum(valid_sdrs) / len(valid_sdrs), 3) if valid_sdrs else None

    stem_mstfts: Dict[str, Optional[float]] = {
        stem: (round(stem_mstft_sums[k] / stem_mstft_counts[k], 4) if stem_mstft_counts[k] > 0 else None)
        for k, stem in enumerate(STEM_NAMES)
    }
    valid_mstfts = [v for v in stem_mstfts.values() if v is not None]
    mean_mstft = round(sum(valid_mstfts) / len(valid_mstfts), 4) if valid_mstfts else None
    max_mstft = round(max(valid_mstfts), 4) if valid_mstfts else None
    acc_rep = acceptance_report(stem_sdrs, stem_mstfts)
    sel_key = acceptance_selection_key(stem_sdrs, stem_mstfts)

    return {
        "val_loss": total_loss / max(1, n_batches),
        "val_mean_sdr": mean_sdr,
        "val_stem_sdr": stem_sdrs,
        "val_mean_mstft": mean_mstft,
        "val_max_mstft": max_mstft,
        "val_stem_mstft": stem_mstfts,
        "val_acceptance": acc_rep,
        "val_selection_key": list(sel_key),
    }


def main() -> None:
    args = parse_args()
    if not args.synthetic and not args.data_dir:
        raise SystemExit("Pass either --data-dir <packed_dataset> or --synthetic for a smoke run.")

    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
        if torch.cuda.get_device_capability(0)[0] >= 8:
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.backends.cudnn.allow_tf32 = True

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp, amp_dtype = resolve_amp(args.amp, device)

    num_workers = (
        args.num_workers
        if args.num_workers is not None
        else (0 if args.synthetic else min(6, max(2, (os.cpu_count() or 2) // 2)))
    )

    print(
        f"Device: {device}"
        + (f" ({torch.cuda.get_device_name(0)})" if device.type == "cuda" else "")
        + f" | AMP: {amp_dtype if use_amp else 'fp32'} | "
        f"Mamba-3: {'mamba_ssm Triton' if HAS_MAMBA3_KERNEL else 'PyTorch Ref'} | "
        f"workers={num_workers}"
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
        donor_stems = tuple(s.strip() for s in args.donor_stems.split(",") if s.strip())
        train_ds = PrepackedSixStemDataset(
            data_dir=args.data_dir,
            split="train",
            segment_seconds=args.segment_seconds,
            samples_per_epoch=args.samples_per_epoch,
            augment=True,
            augment_missing_gp=(not args.no_donor_aug),
            donor_stems=donor_stems,
            donor_prob=args.donor_prob,
            other_donor_prob=args.other_donor_prob,
            cross_track_remix_prob=args.remix_prob,
            full_remix_prob=args.full_remix_prob,
            pitch_speed_prob=args.pitch_speed_prob,
            max_semitones=args.max_semitones,
            eq_prob=args.eq_prob,
            eq_max_db=args.eq_max_db,
            weak_stem_prob=args.weak_stem_prob,
            reject_silent=(not args.no_reject_silent),
            seed=args.seed,
        )
        val_ds = PrepackedSixStemDataset(
            data_dir=args.data_dir,
            split="val",
            segment_seconds=args.segment_seconds,
            samples_per_epoch=args.val_samples,
            augment=False,
            augment_missing_gp=False,
            cross_track_remix_prob=0.0,
            reject_silent=(not args.no_reject_silent),
            seed=args.seed + 10000,
        )

    pin_mem = device.type == "cuda"
    dl_common = {
        "num_workers": num_workers,
        "pin_memory": pin_mem,
        "persistent_workers": bool(num_workers > 0),
    }
    if num_workers > 0:
        dl_common["prefetch_factor"] = 3

    train_loader = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        shuffle=True,
        drop_last=bool(len(train_ds) >= args.batch_size),
        **dl_common,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=args.batch_size,
        shuffle=False,
        drop_last=False,
        **dl_common,
    )

    grad_ckpt: Optional[bool] = True if args.grad_checkpoint else None
    model = build_model(
        preset=args.preset,
        spectral_type=args.spectral_type,
        temporal_type=args.temporal_type,
        num_layers=args.num_layers,
        dropout=args.dropout,
        use_complex_mask=args.complex_mask,
        grad_checkpoint=grad_ckpt,
    ).to(device)
    n_params = sum(p.numel() for p in model.parameters()) / 1e6

    ema = ModelEMA(model, decay=args.ema_decay) if args.ema_decay > 0.0 else None
    print(
        f"Model: AsymmetricSCNet6 ({args.preset}, {args.spectral_type} x {args.temporal_type}, "
        f"mask={'gated_crm' if args.complex_mask else 'direct_spec'}) | "
        f"{n_params:.2f}M params | EMA={'on (' + str(args.ema_decay) + ')' if ema else 'off'}"
    )

    stem_weights = tuple(float(x.strip()) for x in args.stem_weights.split(",") if x.strip())
    if len(stem_weights) != len(STEM_NAMES):
        raise ValueError(f"--stem-weights must have {len(STEM_NAMES)} values, got {stem_weights}")

    criterion = SixStemLoss(
        sdr_weight=args.sdr_weight,
        mstft_weight=args.mstft_weight,
        acc_mstft_weight=args.acc_mstft_weight,
        acc_log_weight=args.acc_log_weight,
        mix_consistency_weight=args.mix_weight,
        sdr_guard_weight=args.sdr_guard_weight,
        sdr_margin_db=args.sdr_margin_db,
        complex_weight=args.complex_weight,
        low_energy_over_weight=args.low_energy_weight,
        stem_excess_mean_weight=args.stem_excess_weight,
        stem_excess_max_weight=args.stem_excess_weight,
        stem_mstft_target=args.stem_mstft_target,
        stem_weights=stem_weights,
    ).to(device)
    optimizer = torch.optim.AdamW(model.configure_param_groups(weight_decay=args.weight_decay), lr=args.lr)
    scaler = torch.amp.GradScaler("cuda", enabled=(use_amp and amp_dtype == torch.float16))

    steps_per_epoch = max(1, math.ceil(len(train_loader) / float(args.grad_accum)))
    total_opt_steps = steps_per_epoch * args.epochs
    warmup_steps = steps_per_epoch * args.warmup_epochs

    ckpt_dir = Path(args.checkpoint_dir)
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    latest_path = ckpt_dir / "latest.pt"
    best_sdr_path = ckpt_dir / "best.pt"
    best_balanced_path = ckpt_dir / "best_balanced.pt"
    best_loss_path = ckpt_dir / "best_loss.pt"
    history_path = ckpt_dir / "metrics.jsonl"

    start_epoch = 0
    global_step = 0
    best_val_loss = float("inf")
    best_val_sdr = float("-inf")
    best_selection_key: Tuple[int, float, float, float] = (0, -1e30, -1e30, -1e30)
    swa_accum: Optional[Dict[str, torch.Tensor]] = None
    swa_count = 0

    if args.resume and latest_path.is_file():
        ckpt = torch.load(latest_path, map_location=device, weights_only=False)
        saved_kernel = ckpt.get("has_mamba3_kernel")
        if saved_kernel is not None and bool(saved_kernel) != HAS_MAMBA3_KERNEL:
            raise RuntimeError(
                f"Checkpoint {latest_path} was saved with HAS_MAMBA3_KERNEL={saved_kernel}, "
                f"but current environment has HAS_MAMBA3_KERNEL={HAS_MAMBA3_KERNEL}. "
                "Use a fresh --checkpoint-dir when switching between PyTorch fallback and official Mamba-3."
            )
        model.load_state_dict(ckpt["model"])
        if ema is not None and ckpt.get("ema") is not None:
            ema.load_state_dict(ckpt["ema"])
        optimizer.load_state_dict(ckpt["optimizer"])
        if "scaler" in ckpt:
            scaler.load_state_dict(ckpt["scaler"])
        start_epoch = int(ckpt["epoch"]) + 1
        global_step = int(ckpt.get("global_step", start_epoch * steps_per_epoch))
        best_val_loss = float(ckpt.get("best_val_loss", float("inf")))
        best_val_sdr = float(ckpt.get("best_val_sdr", float("-inf")))
        raw_sel = ckpt.get("best_selection_key")
        if isinstance(raw_sel, (list, tuple)) and len(raw_sel) == 4:
            best_selection_key = (int(raw_sel[0]), float(raw_sel[1]), float(raw_sel[2]), float(raw_sel[3]))
        print(
            f"Resumed from {latest_path} at epoch {start_epoch} / step {global_step} "
            f"(best_val_sdr={best_val_sdr:.3f} dB, best_val_loss={best_val_loss:.4f})"
        )
    elif args.init_checkpoint:
        init_path = Path(args.init_checkpoint)
        if not init_path.is_file():
            raise FileNotFoundError(f"--init-checkpoint not found: {init_path}")
        init_ckpt = torch.load(init_path, map_location=device, weights_only=False)
        saved_kernel = init_ckpt.get("has_mamba3_kernel")
        if saved_kernel is not None and bool(saved_kernel) != HAS_MAMBA3_KERNEL:
            raise RuntimeError(
                f"Init checkpoint {init_path} was saved with HAS_MAMBA3_KERNEL={saved_kernel}, "
                f"but current environment has HAS_MAMBA3_KERNEL={HAS_MAMBA3_KERNEL}."
            )
        if init_ckpt.get("ema") is not None and "model" in init_ckpt["ema"]:
            model.load_state_dict(init_ckpt["ema"]["model"])
            init_src = "EMA"
        else:
            model.load_state_dict(init_ckpt["model"])
            init_src = "raw"
        if ema is not None:
            ema = ModelEMA(model, decay=args.ema_decay)
        print(
            f"Warm-started from {init_path} ({init_src} weights, source epoch={init_ckpt.get('epoch', '?')})"
        )

    for epoch in range(start_epoch, args.epochs):
        init_lr = lr_for_step(global_step, total_opt_steps, warmup_steps, args.lr, args.min_lr)
        print(f"\n=== Epoch {epoch + 1}/{args.epochs} (step={global_step}/{total_opt_steps}, lr={init_lr:.2e}) ===")

        train_metrics, global_step, last_lr = train_one_epoch(
            model=model,
            ema=ema,
            criterion=criterion,
            loader=train_loader,
            optimizer=optimizer,
            scaler=scaler,
            device=device,
            use_amp=use_amp,
            amp_dtype=amp_dtype,
            grad_accum=args.grad_accum,
            grad_clip=args.grad_clip,
            global_step=global_step,
            total_opt_steps=total_opt_steps,
            warmup_steps=warmup_steps,
            base_lr=args.lr,
            min_lr=args.min_lr,
            log_every=args.log_every,
            epoch=epoch + 1,
        )

        eval_target = ema.ema_model if ema is not None else model
        val_metrics = validate(
            eval_model=eval_target,
            criterion=criterion,
            loader=val_loader,
            device=device,
            use_amp=use_amp,
            amp_dtype=amp_dtype,
        )

        val_loss = float(val_metrics["val_loss"])
        val_sdr = val_metrics["val_mean_sdr"]
        val_sdr_num = float(val_sdr) if val_sdr is not None else float("-inf")
        raw_sel_cur = val_metrics["val_selection_key"]
        cur_sel_key = (
            int(raw_sel_cur[0]),
            float(raw_sel_cur[1]),
            float(raw_sel_cur[2]),
            float(raw_sel_cur[3]),
        )
        tag = "EMA" if ema is not None else "raw"
        print(
            f"  [val/{tag}] loss={val_loss:.4f} | mean_sdr={val_sdr} dB | "
            f"mean_mstft={val_metrics['val_mean_mstft']} (max={val_metrics['val_max_mstft']})"
        )
        print(f"    sdr   : {val_metrics['val_stem_sdr']}")
        print(f"    mstft : {val_metrics['val_stem_mstft']}")

        is_best_sdr = val_sdr_num > best_val_sdr
        is_best_balanced = cur_sel_key > best_selection_key
        is_best_loss = val_loss < best_val_loss
        if is_best_sdr:
            best_val_sdr = val_sdr_num
        if is_best_balanced:
            best_selection_key = cur_sel_key
        if is_best_loss:
            best_val_loss = val_loss

        record = {
            "epoch": epoch + 1,
            "global_step": global_step,
            "lr": last_lr,
            **{f"train_{k}": v for k, v in train_metrics.items()},
            **val_metrics,
        }
        with history_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(record) + "\n")

        state = {
            "epoch": epoch,
            "global_step": global_step,
            "has_mamba3_kernel": HAS_MAMBA3_KERNEL,
            "model": model.state_dict(),
            "ema": ema.state_dict() if ema is not None else None,
            "optimizer": optimizer.state_dict(),
            "scaler": scaler.state_dict(),
            "best_val_loss": best_val_loss,
            "best_val_sdr": best_val_sdr,
            "best_selection_key": list(best_selection_key),
            "args": vars(args),
        }
        torch.save(state, latest_path)
        if is_best_sdr:
            torch.save(state, best_sdr_path)
            print(f"  [ckpt] saved new best SDR -> {best_sdr_path} (val_mean_sdr={best_val_sdr:.3f} dB)")
        if is_best_balanced:
            torch.save(state, best_balanced_path)
            print(
                f"  [ckpt] saved new best balanced -> {best_balanced_path} "
                f"(sel_key={best_selection_key}, mean_sdr={val_sdr} dB, max_mstft={val_metrics['val_max_mstft']})"
            )
        if is_best_loss:
            torch.save(state, best_loss_path)

        if args.swa_last > 0 and epoch >= (args.epochs - args.swa_last):
            src_sd = eval_target.state_dict()
            if swa_accum is None:
                swa_accum = {
                    k: (v.detach().cpu().float().clone() if v.is_floating_point() else v.detach().cpu().clone())
                    for k, v in src_sd.items()
                }
            else:
                for k, v in src_sd.items():
                    if v.is_floating_point():
                        swa_accum[k] += v.detach().cpu().float()
                    else:
                        swa_accum[k] = v.detach().cpu().clone()
            swa_count += 1

    if swa_accum is not None and swa_count > 0:
        swa_sd = {
            k: (v / float(swa_count) if v.is_floating_point() else v)
            for k, v in swa_accum.items()
        }
        swa_path = ckpt_dir / f"swa_last{swa_count}.pt"
        swa_state = {
            "epoch": args.epochs - 1,
            "global_step": global_step,
            "has_mamba3_kernel": HAS_MAMBA3_KERNEL,
            "model": swa_sd,
            "ema": {"model": swa_sd, "decay": args.ema_decay},
            "best_val_loss": best_val_loss,
            "best_val_sdr": best_val_sdr,
            "best_selection_key": list(best_selection_key),
            "args": vars(args),
        }
        torch.save(swa_state, swa_path)
        print(f"  [ckpt] saved SWA checkpoint ({swa_count} epochs) -> {swa_path}")

    print(f"\nTraining complete. Checkpoints saved in {ckpt_dir}")


if __name__ == "__main__":
    main()
