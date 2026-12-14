"""Full-track chunked overlap-add inference & official MDX 2021 SDR evaluator.

Evaluates a trained checkpoint (`best.pt`, automatically preferring EMA weights
when available) across full-length songs in the `test` or `val` split of a
pre-packed MoisesDB directory, and optionally exports separated `.wav` files.

Example:
    python scripts/eval_full_tracks.py \
        --data-dir /content/moisesdb_6stem \
        --checkpoint /content/drive/MyDrive/scnet_runs/mamba3_run1/best.pt \
        --split test \
        --chunk-seconds 6.0 \
        --overlap 0.5 \
        --output-json /content/drive/MyDrive/scnet_runs/mamba3_run1/test_sdr.json
"""

from __future__ import annotations

import argparse
import json
import math
import statistics
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import soundfile as sf
import torch
import torch.nn.functional as F

try:
    from auraloss.freq import MultiResolutionSTFTLoss as _AuralossMRSTFT
except ImportError:
    _AuralossMRSTFT = None

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.constants import SAMPLE_RATE, STEM_NAMES
from src.metrics import (
    ACCEPTANCE_ACTIVE_RMS,
    ACTIVE_MS_THRESHOLD,
    MDX2021_EPS,
    acceptance_mstft_parts,
    acceptance_report,
    acceptance_selection_key,
    mdx2021_sdr,
)
from src.model import build_model


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Evaluate full-song overlap-add MDX 2021 SDR on MoisesDB.")
    p.add_argument("--data-dir", type=str, required=True, help="Pre-packed 6-stem dataset directory.")
    p.add_argument("--checkpoint", type=str, required=True, help="Path to best.pt or latest.pt.")
    p.add_argument("--split", type=str, default="test", choices=["val", "test", "train"])
    p.add_argument("--chunk-seconds", type=float, default=6.0, help="Overlap-add window duration.")
    p.add_argument("--overlap", type=float, default=0.5, help="Fractional overlap in [0.1, 0.9).")
    p.add_argument("--tta", type=int, default=0, choices=[0, 1, 2, 3, 4], help="Test-time augmentation passes (0/1=off, 2=+LR swap, 3=+polarity, 4=+0.25s shift).")
    p.add_argument("--batch-size", type=int, default=4, help="Chunks processed simultaneously per forward call.")
    p.add_argument("--no-ema", action="store_true", help="Use raw model weights instead of EMA weights.")
    p.add_argument("--max-tracks", type=int, default=None)
    p.add_argument("--output-json", type=str, default=None, help="Path to write full per-track SDR JSON.")
    p.add_argument("--save-audio-dir", type=str, default=None, help="Optional folder to save separated .wav stems.")
    return p.parse_args()


@torch.no_grad()
def separate_full_track(
    model: torch.nn.Module,
    mixture: torch.Tensor,
    chunk_samples: int,
    overlap: float,
    batch_size: int,
    device: torch.device,
    use_amp: bool,
    amp_dtype: torch.dtype,
) -> torch.Tensor:
    """Hann-windowed overlap-add separation for `[2, L]` -> `[6, 2, L]` on CPU."""
    total_len = mixture.shape[-1]
    if total_len <= chunk_samples:
        x = mixture.unsqueeze(0).to(device)
        with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
            out = model(x)
        return out.squeeze(0).float().cpu()

    hop = max(1, int(round(chunk_samples * (1.0 - overlap))))
    # Raised-cosine / Hann crossfade window strictly > 0 inside chunk interior
    win = torch.hann_window(chunk_samples, periodic=False, dtype=torch.float32) + 1e-4

    # Right-pad so every sample is covered by full chunk_samples windows
    starts = list(range(0, max(1, total_len - chunk_samples + 1), hop))
    if starts[-1] + chunk_samples < total_len:
        starts.append(total_len - chunk_samples)

    acc = torch.zeros((len(STEM_NAMES), 2, total_len), dtype=torch.float32)
    weight_acc = torch.zeros((1, 1, total_len), dtype=torch.float32)

    for b_start in range(0, len(starts), batch_size):
        batch_offsets = starts[b_start : b_start + batch_size]
        batch_chunks = torch.stack([mixture[:, s : s + chunk_samples] for s in batch_offsets], dim=0).to(device)
        with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
            preds = model(batch_chunks).float().cpu()  # [B, 6, 2, chunk_samples]

        for item_idx, s in enumerate(batch_offsets):
            acc[:, :, s : s + chunk_samples] += preds[item_idx] * win[None, None, :]
            weight_acc[:, :, s : s + chunk_samples] += win[None, None, :]

    return acc / weight_acc.clamp(min=1e-6)


@torch.no_grad()
def separate_full_track_tta(
    model: torch.nn.Module,
    mixture: torch.Tensor,
    chunk_samples: int,
    overlap: float,
    batch_size: int,
    device: torch.device,
    use_amp: bool,
    amp_dtype: torch.dtype,
    tta: int = 0,
    sample_rate: int = SAMPLE_RATE,
) -> torch.Tensor:
    """Overlap-add separation with optional Test-Time Augmentation (L/R swap, polarity, time shift)."""
    n_passes = max(1, int(tta))
    out = separate_full_track(
        model, mixture, chunk_samples, overlap, batch_size, device, use_amp, amp_dtype
    )
    if n_passes == 1:
        return out

    acc = out.clone()
    if n_passes >= 2:
        mix_lr = mixture[[1, 0], :]
        out_lr = separate_full_track(
            model, mix_lr, chunk_samples, overlap, batch_size, device, use_amp, amp_dtype
        )
        acc += out_lr[:, [1, 0], :]
    if n_passes >= 3:
        out_neg = separate_full_track(
            model, -mixture, chunk_samples, overlap, batch_size, device, use_amp, amp_dtype
        )
        acc += -out_neg
    if n_passes >= 4:
        shift = max(1, int(round(0.25 * sample_rate)))
        orig_len = mixture.shape[-1]
        mix_sh = F.pad(mixture, (shift, 0))
        out_sh = separate_full_track(
            model, mix_sh, chunk_samples, overlap, batch_size, device, use_amp, amp_dtype
        )
        acc += out_sh[..., shift : shift + orig_len]

    return acc / float(n_passes)


POSTPROC_MODES = ("direct", "residual_other", "equal_proj")


def apply_postproc_modes(
    pred_stems: torch.Tensor,
    mixture: torch.Tensor,
) -> Dict[str, torch.Tensor]:
    """Build direct, residual-other, and equal-split projection outputs `[6, 2, L]`."""
    res_other = (mixture - pred_stems[:5].sum(dim=0)).unsqueeze(0)
    residual_out = torch.cat([pred_stems[:5], res_other], dim=0)

    residual_all = (mixture - pred_stems.sum(dim=0)) / float(pred_stems.shape[0])
    equal_proj_out = pred_stems + residual_all.unsqueeze(0)

    return {
        "direct": pred_stems,
        "residual_other": residual_out,
        "equal_proj": equal_proj_out,
    }


@torch.no_grad()
def _compute_stem_mstft(
    est_stem: torch.Tensor,
    ref_stem: torch.Tensor,
    auraloss_fn: Optional[torch.nn.Module],
    device: torch.device,
) -> Tuple[float, Optional[float]]:
    """Compute (acceptance_mstft, auraloss_mstft) on one `[2, L]` stem with OOM CPU fallback."""
    def _run(dev: torch.device) -> Tuple[float, Optional[float]]:
        e = est_stem.to(dev, dtype=torch.float32)
        r = ref_stem.to(dev, dtype=torch.float32)
        acc_val = float(acceptance_mstft_parts(r, e)["mstft"].item())
        aur_val: Optional[float] = None
        if auraloss_fn is not None:
            fn = auraloss_fn.to(dev)
            aur_val = float(fn(e.unsqueeze(0), r.unsqueeze(0)).item())
        return acc_val, aur_val

    try:
        return _run(device)
    except torch.cuda.OutOfMemoryError:
        torch.cuda.empty_cache()
        return _run(torch.device("cpu"))


def _summarize_metric(scores: Dict[str, List[float]], ndigits: int = 3) -> Tuple[Dict[str, Optional[float]], Dict[str, Optional[float]], Optional[float], Optional[float]]:
    mean_d: Dict[str, Optional[float]] = {}
    med_d: Dict[str, Optional[float]] = {}
    for stem in STEM_NAMES:
        vals = scores[stem]
        mean_d[stem] = round(sum(vals) / len(vals), ndigits) if vals else None
        med_d[stem] = round(statistics.median(vals), ndigits) if vals else None
    valid_m = [v for v in mean_d.values() if v is not None]
    valid_med = [v for v in med_d.values() if v is not None]
    overall_mean = round(sum(valid_m) / len(valid_m), ndigits) if valid_m else None
    overall_med = round(sum(valid_med) / len(valid_med), ndigits) if valid_med else None
    return mean_d, med_d, overall_mean, overall_med


def _summarize_mode(
    sdr_scores: Dict[str, List[float]],
    acc_mstft_scores: Dict[str, List[float]],
    aur_mstft_scores: Dict[str, List[float]],
) -> Dict[str, object]:
    mean_sdr, med_sdr, ov_mean_sdr, ov_med_sdr = _summarize_metric(sdr_scores, ndigits=3)
    mean_acc, med_acc, ov_mean_acc, ov_med_acc = _summarize_metric(acc_mstft_scores, ndigits=4)
    mean_aur, med_aur, ov_mean_aur, ov_med_aur = _summarize_metric(aur_mstft_scores, ndigits=4)
    valid_acc = [v for v in mean_acc.values() if v is not None]
    valid_aur = [v for v in mean_aur.values() if v is not None]
    acc_rep = acceptance_report(mean_sdr, mean_acc)
    sel_key = acceptance_selection_key(mean_sdr, mean_acc)
    return {
        "mean_sdr_db": mean_sdr,
        "median_sdr_db": med_sdr,
        "overall_mean_sdr_db": ov_mean_sdr,
        "overall_median_sdr_db": ov_med_sdr,
        "mean_acceptance_mstft": mean_acc,
        "median_acceptance_mstft": med_acc,
        "overall_mean_acceptance_mstft": ov_mean_acc,
        "overall_median_acceptance_mstft": ov_med_acc,
        "max_acceptance_mstft": round(max(valid_acc), 4) if valid_acc else None,
        "mean_auraloss_mstft": mean_aur,
        "median_auraloss_mstft": med_aur,
        "overall_mean_auraloss_mstft": ov_mean_aur,
        "overall_median_auraloss_mstft": ov_med_aur,
        "max_auraloss_mstft": round(max(valid_aur), 4) if valid_aur else None,
        "acceptance_check": acc_rep,
        "selection_key": list(sel_key),
    }


def main() -> None:
    args = parse_args()
    if not (0.0 <= args.overlap < 0.95):
        raise ValueError("--overlap must be in [0.0, 0.95)")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = device.type == "cuda"
    amp_dtype = (
        torch.bfloat16
        if (use_amp and torch.cuda.get_device_capability(device)[0] >= 8 and torch.cuda.is_bf16_supported())
        else (torch.float16 if use_amp else torch.float32)
    )

    ckpt = torch.load(args.checkpoint, map_location=device, weights_only=False)
    saved_args = ckpt.get("args", {})
    model = build_model(
        preset=saved_args.get("preset", "default"),
        spectral_type=saved_args.get("spectral_type", "rope_attn"),
        temporal_type=saved_args.get("temporal_type", "mamba3"),
        num_layers=saved_args.get("num_layers"),
        dropout=0.0,
        use_complex_mask=bool(saved_args.get("complex_mask", False)),
        grad_checkpoint=False,
    ).to(device)

    if (not args.no_ema) and ckpt.get("ema") is not None and "model" in ckpt["ema"]:
        model.load_state_dict(ckpt["ema"]["model"])
        weight_source = "EMA"
    else:
        model.load_state_dict(ckpt["model"])
        weight_source = "raw"
    model.eval()
    print(f"Loaded {args.checkpoint} ({weight_source} weights, epoch={ckpt.get('epoch', '?')}) on {device}")

    data_dir = Path(args.data_dir)
    manifest = json.loads((data_dir / "manifest.json").read_text(encoding="utf-8"))
    ext = manifest.get("format", "flac")
    sr = int(manifest.get("sample_rate", SAMPLE_RATE))
    tracks = [t for t in manifest["tracks"] if t.get("split") == args.split]
    if args.max_tracks is not None:
        tracks = tracks[: args.max_tracks]
    if not tracks:
        raise SystemExit(f"No tracks found for split={args.split!r}")

    chunk_samples = int(round(args.chunk_seconds * sr))
    auraloss_fn = _AuralossMRSTFT().to(device) if _AuralossMRSTFT is not None else None
    sdr_scores_by_mode: Dict[str, Dict[str, List[float]]] = {
        mode: {name: [] for name in STEM_NAMES} for mode in POSTPROC_MODES
    }
    acc_mstft_by_mode: Dict[str, Dict[str, List[float]]] = {
        mode: {name: [] for name in STEM_NAMES} for mode in POSTPROC_MODES
    }
    aur_mstft_by_mode: Dict[str, Dict[str, List[float]]] = {
        mode: {name: [] for name in STEM_NAMES} for mode in POSTPROC_MODES
    }
    track_reports: List[Dict] = []

    save_dir = Path(args.save_audio_dir) if args.save_audio_dir else None
    t0 = time.perf_counter()

    for idx, meta in enumerate(tracks, start=1):
        tid = meta["track_id"]
        num_frames = int(meta["num_frames"])
        refs: List[torch.Tensor] = []
        for stem in STEM_NAMES:
            p = data_dir / tid / f"{stem}.{ext}"
            if p.is_file():
                audio, _ = sf.read(str(p), dtype="float32", always_2d=True)
                arr = np.ascontiguousarray(audio.T[:2], dtype=np.float32)
                if arr.shape[0] == 1:
                    arr = np.repeat(arr, 2, axis=0)
                refs.append(torch.from_numpy(arr[:, :num_frames]))
            else:
                refs.append(torch.zeros((2, num_frames), dtype=torch.float32))

        target_stems = torch.stack(refs, dim=0)  # [6, 2, L]
        mixture = target_stems.sum(dim=0)  # [2, L]

        pred_stems = separate_full_track_tta(
            model=model,
            mixture=mixture,
            chunk_samples=chunk_samples,
            overlap=args.overlap,
            batch_size=args.batch_size,
            device=device,
            use_amp=use_amp,
            amp_dtype=amp_dtype,
            tta=args.tta,
            sample_rate=sr,
        )

        ref_ms = target_stems.pow(2).mean(dim=(-2, -1))
        active_meta = meta.get("active_stems", {})
        mode_outputs = apply_postproc_modes(pred_stems, mixture)
        per_mode_track_sdrs: Dict[str, Dict[str, Optional[float]]] = {}
        per_mode_track_acc_mstft: Dict[str, Dict[str, Optional[float]]] = {}
        per_mode_track_aur_mstft: Dict[str, Dict[str, Optional[float]]] = {}

        for mode, out_stems in mode_outputs.items():
            sdrs = mdx2021_sdr(out_stems, target_stems, eps=MDX2021_EPS)  # [6]
            t_sdrs: Dict[str, Optional[float]] = {}
            t_acc_m: Dict[str, Optional[float]] = {}
            t_aur_m: Dict[str, Optional[float]] = {}
            for k, stem in enumerate(STEM_NAMES):
                ms_k = float(ref_ms[k].item())
                rms_k = math.sqrt(max(0.0, ms_k))
                meta_on = bool(active_meta.get(stem, True))

                if (not meta_on) or ms_k <= ACTIVE_MS_THRESHOLD:
                    t_sdrs[stem] = None
                else:
                    val = float(sdrs[k].item())
                    t_sdrs[stem] = round(val, 3)
                    sdr_scores_by_mode[mode][stem].append(val)

                if (not meta_on) or rms_k < ACCEPTANCE_ACTIVE_RMS:
                    t_acc_m[stem] = None
                    t_aur_m[stem] = None
                else:
                    acc_val, aur_val = _compute_stem_mstft(
                        out_stems[k], target_stems[k], auraloss_fn, device
                    )
                    t_acc_m[stem] = round(acc_val, 4)
                    acc_mstft_by_mode[mode][stem].append(acc_val)
                    if aur_val is not None and ms_k > ACTIVE_MS_THRESHOLD:
                        t_aur_m[stem] = round(aur_val, 4)
                        aur_mstft_by_mode[mode][stem].append(aur_val)
                    else:
                        t_aur_m[stem] = None

            per_mode_track_sdrs[mode] = t_sdrs
            per_mode_track_acc_mstft[mode] = t_acc_m
            per_mode_track_aur_mstft[mode] = t_aur_m

        track_reports.append(
            {
                "track_id": tid,
                "artist": meta.get("artist"),
                "sdrs_db": per_mode_track_sdrs["direct"],
                "acceptance_mstft": per_mode_track_acc_mstft["direct"],
                "auraloss_mstft": per_mode_track_aur_mstft["direct"],
                "modes": per_mode_track_sdrs,
                "modes_acceptance_mstft": per_mode_track_acc_mstft,
                "modes_auraloss_mstft": per_mode_track_aur_mstft,
            }
        )
        print(
            f"  [{idx:02d}/{len(tracks):02d}] {tid} | direct_sdr={per_mode_track_sdrs['direct']} "
            f"| eq_other_sdr={per_mode_track_sdrs['equal_proj']['other']} "
            f"| eq_other_mstft={per_mode_track_acc_mstft['equal_proj']['other']}"
        )

        if save_dir is not None:
            out_track_dir = save_dir / tid
            out_track_dir.mkdir(parents=True, exist_ok=True)
            for k, stem in enumerate(STEM_NAMES):
                sf.write(str(out_track_dir / f"{stem}.wav"), pred_stems[k].numpy().T, sr, subtype="PCM_16")

    summaries = {
        mode: _summarize_mode(
            sdr_scores_by_mode[mode],
            acc_mstft_by_mode[mode],
            aur_mstft_by_mode[mode],
        )
        for mode in POSTPROC_MODES
    }
    elapsed = time.perf_counter() - t0
    print(f"\n=== Full-Track Evaluation ({args.split}, {len(tracks)} songs, {elapsed:.1f}s) ===")
    for mode in POSTPROC_MODES:
        s = summaries[mode]
        acc = s["acceptance_check"]
        status = "PASS" if acc["passed"] else "FAIL"
        print(f"\n--- Mode: {mode} [Acceptance: {status}] ---")
        print(f"  SDR Mean (dB)        : {s['mean_sdr_db']} | Avg = {s['overall_mean_sdr_db']} dB")
        print(f"  SDR Median (dB)      : {s['median_sdr_db']} | Avg = {s['overall_median_sdr_db']} dB")
        print(f"  Accept M-STFT Mean   : {s['mean_acceptance_mstft']} | Avg = {s['overall_mean_acceptance_mstft']} (Max = {s['max_acceptance_mstft']})")
        print(f"  Accept M-STFT Median : {s['median_acceptance_mstft']} | Avg = {s['overall_median_acceptance_mstft']}")
        if auraloss_fn is not None:
            print(f"  Auraloss M-STFT Mean : {s['mean_auraloss_mstft']} | Avg = {s['overall_mean_auraloss_mstft']} (Max = {s['max_auraloss_mstft']})")
        print(f"  Failed SDR (<5.0)    : {acc['failed_sdr_stems']} | Failed M-STFT (>=1.3): {acc['failed_mstft_stems']}")

    if args.output_json:
        out_path = Path(args.output_json)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "split": args.split,
            "checkpoint": args.checkpoint,
            "weights": weight_source,
            "num_tracks": len(tracks),
            "mean_sdr_db": summaries["direct"]["mean_sdr_db"],
            "median_sdr_db": summaries["direct"]["median_sdr_db"],
            "overall_mean_sdr_db": summaries["direct"]["overall_mean_sdr_db"],
            "overall_median_sdr_db": summaries["direct"]["overall_median_sdr_db"],
            "mean_acceptance_mstft": summaries["direct"]["mean_acceptance_mstft"],
            "mean_auraloss_mstft": summaries["direct"]["mean_auraloss_mstft"],
            "acceptance_check": summaries["direct"]["acceptance_check"],
            "modes": summaries,
            "tracks": track_reports,
        }
        out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        print(f"\nSaved detailed evaluation report -> {out_path}")


if __name__ == "__main__":
    main()
