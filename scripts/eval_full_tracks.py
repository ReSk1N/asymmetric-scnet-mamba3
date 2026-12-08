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
import statistics
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import soundfile as sf
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.constants import SAMPLE_RATE, STEM_NAMES
from src.metrics import ACTIVE_MS_THRESHOLD, MDX2021_EPS, mdx2021_sdr
from src.model import build_model


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Evaluate full-song overlap-add MDX 2021 SDR on MoisesDB.")
    p.add_argument("--data-dir", type=str, required=True, help="Pre-packed 6-stem dataset directory.")
    p.add_argument("--checkpoint", type=str, required=True, help="Path to best.pt or latest.pt.")
    p.add_argument("--split", type=str, default="test", choices=["val", "test", "train"])
    p.add_argument("--chunk-seconds", type=float, default=6.0, help="Overlap-add window duration.")
    p.add_argument("--overlap", type=float, default=0.5, help="Fractional overlap in [0.1, 0.9).")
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


def _summarize_scores(scores: Dict[str, List[float]]) -> Dict[str, object]:
    mean_d: Dict[str, Optional[float]] = {}
    med_d: Dict[str, Optional[float]] = {}
    for stem in STEM_NAMES:
        vals = scores[stem]
        mean_d[stem] = round(sum(vals) / len(vals), 3) if vals else None
        med_d[stem] = round(statistics.median(vals), 3) if vals else None
    valid_m = [v for v in mean_d.values() if v is not None]
    valid_med = [v for v in med_d.values() if v is not None]
    return {
        "mean_sdr_db": mean_d,
        "median_sdr_db": med_d,
        "overall_mean_sdr_db": round(sum(valid_m) / len(valid_m), 3) if valid_m else None,
        "overall_median_sdr_db": round(sum(valid_med) / len(valid_med), 3) if valid_med else None,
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
    scores_by_mode: Dict[str, Dict[str, List[float]]] = {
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

        pred_stems = separate_full_track(
            model=model,
            mixture=mixture,
            chunk_samples=chunk_samples,
            overlap=args.overlap,
            batch_size=args.batch_size,
            device=device,
            use_amp=use_amp,
            amp_dtype=amp_dtype,
        )

        ref_ms = target_stems.pow(2).mean(dim=(-2, -1))
        active_meta = meta.get("active_stems", {})
        mode_outputs = apply_postproc_modes(pred_stems, mixture)
        per_mode_track_sdrs: Dict[str, Dict[str, Optional[float]]] = {}

        for mode, out_stems in mode_outputs.items():
            sdrs = mdx2021_sdr(out_stems, target_stems, eps=MDX2021_EPS)  # [6]
            t_sdrs: Dict[str, Optional[float]] = {}
            for k, stem in enumerate(STEM_NAMES):
                if (not active_meta.get(stem, True)) or float(ref_ms[k].item()) <= ACTIVE_MS_THRESHOLD:
                    t_sdrs[stem] = None
                else:
                    val = float(sdrs[k].item())
                    t_sdrs[stem] = round(val, 3)
                    scores_by_mode[mode][stem].append(val)
            per_mode_track_sdrs[mode] = t_sdrs

        track_reports.append(
            {
                "track_id": tid,
                "artist": meta.get("artist"),
                "sdrs_db": per_mode_track_sdrs["direct"],
                "modes": per_mode_track_sdrs,
            }
        )
        print(
            f"  [{idx:02d}/{len(tracks):02d}] {tid} | direct={per_mode_track_sdrs['direct']} "
            f"| res_other={per_mode_track_sdrs['residual_other']['other']} "
            f"| eq_other={per_mode_track_sdrs['equal_proj']['other']}"
        )

        if save_dir is not None:
            out_track_dir = save_dir / tid
            out_track_dir.mkdir(parents=True, exist_ok=True)
            for k, stem in enumerate(STEM_NAMES):
                sf.write(str(out_track_dir / f"{stem}.wav"), pred_stems[k].numpy().T, sr, subtype="PCM_16")

    summaries = {mode: _summarize_scores(scores_by_mode[mode]) for mode in POSTPROC_MODES}
    elapsed = time.perf_counter() - t0
    print(f"\n=== Full-Track MDX 2021 SDR Comparison ({args.split}, {len(tracks)} songs, {elapsed:.1f}s) ===")
    for mode in POSTPROC_MODES:
        s = summaries[mode]
        print(f"[{mode:14s}] Mean   : {s['mean_sdr_db']} | Avg = {s['overall_mean_sdr_db']} dB")
        print(f"[{mode:14s}] Median : {s['median_sdr_db']} | Avg = {s['overall_median_sdr_db']} dB")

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
            "modes": summaries,
            "tracks": track_reports,
        }
        out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        print(f"Saved detailed evaluation report -> {out_path}")


if __name__ == "__main__":
    main()
