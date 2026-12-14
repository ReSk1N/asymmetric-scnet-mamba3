"""Evaluate AsymmetricSCNet6 using the exact `bs-roformer-sw_v2` protocols.

Implements both evaluation suites from `bs-roformer-sw_v2` verbatim so results
are 100% apples-to-apples comparable against BS-RoFormer-SW and HTDemucs-6s:

  1. Formal Acceptance Suite (`sw-acceptance-v2`, matching `bs_roformer/acceptance.py`
     and `scripts/eval_moisesdb_test.py` / `scripts/run_acceptance.py`):
       - Active gate: stereo RMS >= 1e-4
       - MDX-2021 SDR: 10*log10((sum(ref^2)+1e-7)/(sum((ref-est)^2)+1e-7))
       - Acceptance M-STFT: mono-averaged Hann STFT over FFT=(512, 1024, 2048),
         hop=(128, 256, 512), clamp_min(1e-8), decomposed into
         `spectral_convergence` + `log_magnitude`
       - Silent-stem leakage: `silent_prediction_rms_mean`
       - 12-criterion verdict: every stem mean SDR >= 5.0 dB and M-STFT < 1.3
       - Optional `--max-seconds` (+ `--prefer-active-stems`) matching `sw_common.py`

  2. Diagnostic BSS Eval v4 Suite (optional `--with-museval`, matching
     `evaluate_6stem.py` & `bs_roformer/metrics.py`):
       - `museval` BSS Eval v4 1.0s non-overlapping multichannel median SDR/SIR/SAR
       - 4-resolution stereo MR-STFT distance (`fft_sizes=(4096, 2048, 1024, 512)`)

Example:
    python scripts/eval_bsroformer_protocol.py \
        --data-dir /content/moisesdb_6stem \
        --checkpoint /content/drive/MyDrive/scnet_runs/mamba3_clean_v3/best_balanced.pt \
        --split test --with-museval \
        --output-json /content/drive/MyDrive/scnet_runs/mamba3_clean_v3/test_bsroformer_protocol.json
"""

from __future__ import annotations

import argparse
import concurrent.futures
import gc
import json
import math
import multiprocessing
import os
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import soundfile as sf
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.eval_full_tracks import apply_postproc_modes, separate_full_track_tta
from src.constants import SAMPLE_RATE, STEM_NAMES
from src.model import build_model

# Exact `bs_roformer/acceptance.py` stem ordering & constants
BSR_STEMS: Tuple[str, ...] = ("vocals", "drums", "bass", "piano", "guitar", "other")
BSR_FFT_SIZES: Tuple[int, ...] = (512, 1024, 2048)
BSR_HOP_SIZES: Tuple[int, ...] = (128, 256, 512)
BSR_SILENT_RMS: float = 1e-4
BSR_SDR_MIN: float = 5.0
BSR_MSTFT_MAX: float = 1.3
DIAG_FFT_SIZES: Tuple[int, ...] = (4096, 2048, 1024, 512)


def _stem_rms(wav: torch.Tensor) -> float:
    return float(wav.float().square().mean().sqrt().item())


def find_active_window(
    refs_full: Dict[str, torch.Tensor],
    window_samples: int,
    prefer_stems: Sequence[str] = ("other",),
    sample_rate: int = SAMPLE_RATE,
) -> Tuple[int, Dict[str, object]]:
    """Verbatim `sw_common.find_active_window` for windowed acceptance checks."""
    length = min(w.shape[-1] for w in refs_full.values())
    if length <= window_samples:
        return 0, {
            "start_sec": 0.0,
            "window_sec": length / float(sample_rate),
            "active_stems": [s for s, w in refs_full.items() if _stem_rms(w[..., :length]) >= BSR_SILENT_RMS],
        }

    hop = max(sample_rate // 2, window_samples // 8)
    best_start = 0
    best_key = None
    for start in range(0, length - window_samples + 1, hop):
        end = start + window_samples
        prefer_n = 0
        prefer_e = 0.0
        all_n = 0
        all_e = 0.0
        for name, wav in refs_full.items():
            e = _stem_rms(wav[..., start:end])
            active = e >= BSR_SILENT_RMS
            all_e += e
            if active:
                all_n += 1
            if name in prefer_stems:
                prefer_e += e
                if active:
                    prefer_n += 1
        key = (prefer_n, prefer_e, all_n, all_e)
        if best_key is None or key > best_key:
            best_key = key
            best_start = start

    end = best_start + window_samples
    return best_start, {
        "start_sec": best_start / float(sample_rate),
        "window_sec": window_samples / float(sample_rate),
        "active_stems": [s for s, w in refs_full.items() if _stem_rms(w[..., best_start:end]) >= BSR_SILENT_RMS],
    }


@torch.no_grad()
def bsr_mstft_parts(ref: torch.Tensor, est: torch.Tensor, device: torch.device) -> Dict[str, object]:
    """Verbatim `bs_roformer.acceptance.mstft_parts` on `[2, L]` with OOM CPU fallback."""
    def _run(dev: torch.device) -> Dict[str, object]:
        r_m = ref.to(dev, dtype=torch.float32).mean(dim=-2)
        e_m = est.to(dev, dtype=torch.float32).mean(dim=-2)
        if r_m.shape != e_m.shape:
            raise ValueError("reference and estimate shapes differ")
        if r_m.shape[-1] <= 1024:
            raise ValueError("acceptance audio must exceed 1024 samples")
        r_flat = r_m.reshape(1, -1)
        e_flat = e_m.reshape(1, -1)
        sc_list, log_list = [], []
        for size, hop in zip(BSR_FFT_SIZES, BSR_HOP_SIZES):
            window = torch.hann_window(size, device=dev)
            r = torch.stft(r_flat, size, hop, size, window, return_complex=True).abs().clamp_min(1e-8)
            e = torch.stft(e_flat, size, hop, size, window, return_complex=True).abs().clamp_min(1e-8)
            sc_list.append(torch.linalg.vector_norm(e - r, dim=(-2, -1)) / torch.linalg.vector_norm(r, dim=(-2, -1)))
            log_list.append((r.log() - e.log()).abs().mean(dim=(-2, -1)))
        sc = torch.stack(sc_list, dim=-1)[0]
        logmag = torch.stack(log_list, dim=-1)[0]
        return {
            "mstft": float((sc + logmag).mean().item()),
            "spectral_convergence": float(sc.mean().item()),
            "log_magnitude": float(logmag.mean().item()),
            "per_resolution": [float(v) for v in (sc + logmag).tolist()],
        }

    try:
        return _run(device)
    except torch.cuda.OutOfMemoryError:
        torch.cuda.empty_cache()
        return _run(torch.device("cpu"))


def bsr_sdr(ref: torch.Tensor, est: torch.Tensor) -> float:
    """Verbatim `bs_roformer.acceptance.sdr`."""
    r = ref.float()
    e = est.float()
    return float(10.0 * torch.log10((r.square().sum() + 1e-7) / ((r - e).square().sum() + 1e-7)).item())


def bsr_score_track(
    refs: Dict[str, torch.Tensor],
    estimates: Dict[str, torch.Tensor],
    device: torch.device,
) -> Dict[str, Dict[str, object]]:
    """Verbatim `bs_roformer.acceptance.score_track`."""
    scores: Dict[str, Dict[str, object]] = {}
    for stem in BSR_STEMS:
        ref, est = refs[stem], estimates[stem]
        if ref.shape != est.shape or not torch.isfinite(ref).all() or not torch.isfinite(est).all():
            raise ValueError(f"invalid reference/output for {stem}")
        active = _stem_rms(ref) >= BSR_SILENT_RMS
        row: Dict[str, object] = {
            "active": active,
            "sdr": None,
            "mstft": None,
            "prediction_rms": _stem_rms(est),
        }
        if active:
            parts = bsr_mstft_parts(ref, est, device)
            row["sdr"] = bsr_sdr(ref, est)
            row.update(parts)
        scores[stem] = row
    return scores


def bsr_aggregate_scores(rows: List[Dict[str, Dict[str, object]]]) -> Dict[str, Dict[str, object]]:
    """Verbatim `bs_roformer.acceptance.aggregate_scores`."""
    result: Dict[str, Dict[str, object]] = {}
    for stem in BSR_STEMS:
        active = [r[stem] for r in rows if r.get(stem, {}).get("active", r.get(stem, {}).get("sdr") is not None)]
        item: Dict[str, object] = {"n_active": len(active)}
        for key in ("sdr", "mstft", "spectral_convergence", "log_magnitude"):
            vals = [float(r[key]) for r in active if r.get(key) is not None]
            item[key] = (sum(vals) / len(vals)) if vals else None
        silent = [
            float(r[stem]["prediction_rms"])
            for r in rows
            if stem in r and not r[stem].get("active", True) and "prediction_rms" in r[stem]
        ]
        item["silent_prediction_rms_mean"] = (sum(silent) / len(silent)) if silent else None
        result[stem] = item
    return result


def bsr_acceptance(per_stem: Dict[str, Dict[str, object]]) -> Dict[str, object]:
    """Verbatim `bs_roformer.acceptance.acceptance`."""
    present = [
        s
        for s in BSR_STEMS
        if all(
            isinstance(per_stem.get(s, {}).get(k), (float, int))
            and math.isfinite(float(per_stem[s][k]))  # type: ignore[arg-type]
            for k in ("sdr", "mstft")
        )
    ]
    complete = len(present) == 6
    sd = [float(per_stem[s]["sdr"]) for s in present]  # type: ignore[arg-type]
    ms = [float(per_stem[s]["mstft"]) for s in present]  # type: ignore[arg-type]
    total = (sum(ms) / len(ms)) if ms else None
    sdr_ok = complete and min(sd) >= BSR_SDR_MIN
    mstft_ok = complete and max(ms) < BSR_MSTFT_MAX
    return {
        "complete": complete,
        "present_stems": present,
        "mstft_total": total,
        "sdr_mean": (sum(sd) / len(sd)) if sd else None,
        "min_sdr": min(sd) if sd else None,
        "max_mstft": max(ms) if ms else None,
        "failed_sdr_stems": [s for s in present if float(per_stem[s]["sdr"]) < BSR_SDR_MIN],  # type: ignore[arg-type]
        "failed_mstft_stems": [s for s in present if float(per_stem[s]["mstft"]) >= BSR_MSTFT_MAX],  # type: ignore[arg-type]
        "missing_stems": [s for s in BSR_STEMS if s not in present],
        "per_stem_sdr_ok": sdr_ok,
        "per_stem_mstft_ok": mstft_ok,
        "passed": bool(sdr_ok and mstft_ok),
    }


def bsr_selection_key(per_stem: Dict[str, Dict[str, object]]) -> Tuple[int, float, float, float]:
    """Verbatim `bs_roformer.acceptance.selection_key`."""
    rep = bsr_acceptance(per_stem)
    if not rep["complete"]:
        return (0, -1e30, -1e30, -1e30)
    deficits = [max(0.0, (BSR_SDR_MIN - float(per_stem[s]["sdr"])) / BSR_SDR_MIN) for s in BSR_STEMS]  # type: ignore[arg-type]
    deficits.extend(max(0.0, (float(per_stem[s]["mstft"]) - BSR_MSTFT_MAX) / BSR_MSTFT_MAX) for s in BSR_STEMS)  # type: ignore[arg-type]
    return (int(bool(rep["passed"])), -max(deficits), -sum(deficits), -float(rep["mstft_total"]))  # type: ignore[arg-type]


@torch.no_grad()
def diag_mrstft_distance(
    reference: torch.Tensor,
    estimate: torch.Tensor,
    device: torch.device,
    fft_sizes: Tuple[int, ...] = DIAG_FFT_SIZES,
    eps: float = 1e-7,
) -> np.ndarray:
    """Verbatim `bs_roformer.metrics.multi_resolution_stft_distance` on `[K_act, 2, L]`."""
    def _run(dev: torch.device) -> np.ndarray:
        vals: List[float] = []
        for idx in range(reference.shape[0]):
            r = reference[idx].to(dev, dtype=torch.float32)
            e = estimate[idx].to(dev, dtype=torch.float32)
            per_res: List[float] = []
            for size in fft_sizes:
                if r.shape[-1] < size:
                    continue
                win = torch.hann_window(size, device=dev)
                r_mag = torch.stft(r, size, hop_length=size // 4, window=win, return_complex=True).abs()
                e_mag = torch.stft(e, size, hop_length=size // 4, window=win, return_complex=True).abs()
                sc = torch.linalg.vector_norm(e_mag - r_mag) / torch.linalg.vector_norm(r_mag).clamp_min(eps)
                lm = (torch.log(e_mag + eps) - torch.log(r_mag + eps)).abs().mean()
                per_res.append(float((sc + lm).item()))
            vals.append(float(sum(per_res) / len(per_res)) if per_res else float("nan"))
        return np.asarray(vals, dtype=np.float64)

    try:
        return _run(device)
    except torch.cuda.OutOfMemoryError:
        torch.cuda.empty_cache()
        return _run(torch.device("cpu"))


def diag_museval_sdr_sir_sar(
    reference: np.ndarray,
    estimate: np.ndarray,
    sample_rate: int,
    window_seconds: float = 1.0,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Verbatim `bs_roformer.metrics.museval_sdr_sir_sar`."""
    from museval.metrics import bss_eval

    window = max(1, round(window_seconds * sample_rate))
    sdr, _isr, sir, sar, _perm = bss_eval(
        np.transpose(reference, (0, 2, 1)),
        np.transpose(estimate, (0, 2, 1)),
        window=window,
        hop=window,
        compute_permutation=False,
        framewise_filters=False,
        bsseval_sources_version=False,
    )
    reduce_sdr = tuple(range(1, sdr.ndim))
    reduce_sir = tuple(range(1, sir.ndim))
    reduce_sar = tuple(range(1, sar.ndim))
    return (
        np.nanmedian(sdr, axis=reduce_sdr),
        np.nanmedian(sir, axis=reduce_sir),
        np.nanmedian(sar, axis=reduce_sar),
    )


def _museval_worker(
    task: Tuple[str, np.ndarray, np.ndarray, List[int], List[float], int, float],
) -> Tuple[str, List[Dict[str, object]], Optional[str]]:
    """Top-level worker for parallel CPU `museval` BSS Eval v4 scoring."""
    tid, ref_np, est_np, active_src_indices, mr_list, sr, bss_win = task
    n_act = len(active_src_indices)
    sdr_v = np.full((n_act,), np.nan, dtype=np.float64)
    sir_v = np.full((n_act,), np.nan, dtype=np.float64)
    sar_v = np.full((n_act,), np.nan, dtype=np.float64)
    err_msg: Optional[str] = None
    try:
        sdr_v, sir_v, sar_v = diag_museval_sdr_sir_sar(ref_np, est_np, sr, bss_win)
    except Exception as exc:
        err_msg = str(exc)

    rows: List[Dict[str, object]] = []
    for loc_i, src_i in enumerate(active_src_indices):
        rows.append(
            {
                "track_id": tid,
                "stem": BSR_STEMS[src_i],
                "sdr_db": float(sdr_v[loc_i]),
                "sir_db": float(sir_v[loc_i]),
                "sar_db": float(sar_v[loc_i]),
                "mrstft": float(mr_list[loc_i]),
            }
        )
    return tid, rows, err_msg


def _finite_median(values: List[float]) -> Optional[float]:
    arr = np.asarray([v for v in values if np.isfinite(v)], dtype=np.float64)
    return round(float(np.median(arr)), 4) if arr.size else None


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Evaluate AsymmetricSCNet6 under exact bs-roformer-sw_v2 protocols.")
    p.add_argument("--data-dir", type=str, required=True, help="Pre-packed MoisesDB 6-stem directory.")
    p.add_argument("--checkpoint", type=str, required=True, help="Checkpoint path (.pt).")
    p.add_argument("--split", type=str, default="test", choices=["val", "test", "train"])
    p.add_argument("--mode", type=str, default="direct", choices=["direct", "residual_other", "equal_proj"])
    p.add_argument("--chunk-seconds", type=float, default=6.0)
    p.add_argument("--overlap", type=float, default=0.5)
    p.add_argument("--tta", type=int, default=0, choices=[0, 1, 2, 3, 4], help="Test-time augmentation passes (0/1=off, 2=+LR swap, 3=+polarity, 4=+0.25s shift).")
    p.add_argument("--batch-size", type=int, default=4)
    p.add_argument("--no-ema", action="store_true")
    p.add_argument("--max-tracks", type=int, default=None)
    p.add_argument("--max-seconds", type=float, default=None, help="Optional excerpt length (e.g. 20.0 like run_acceptance.py).")
    p.add_argument("--prefer-active-stems", nargs="+", default=None, help="With --max-seconds, pick window maximizing these stems.")
    p.add_argument("--with-museval", action="store_true", help="Also run bs-roformer-sw_v2 evaluate_6stem.py museval BSS Eval v4 + 4-FFT MR-STFT.")
    p.add_argument("--museval-workers", type=int, default=min(4, max(1, (os.cpu_count() or 2) // 2)), help="Parallel CPU workers for museval BSS Eval v4.")
    p.add_argument("--bss-window-seconds", type=float, default=1.0)
    p.add_argument("--output-json", type=str, default=None)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = device.type == "cuda"
    amp_dtype = (
        torch.bfloat16
        if (use_amp and torch.cuda.get_device_capability(device)[0] >= 8 and torch.cuda.is_bf16_supported())
        else (torch.float16 if use_amp else torch.float32)
    )

    museval_available = False
    if args.with_museval:
        try:
            import museval  # noqa: F401
            museval_available = True
        except Exception as exc:
            print(f"[warn] museval unavailable ({exc}); will still compute 4-FFT stereo MR-STFT without BSS Eval v4.")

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
    print(
        f"Loaded {args.checkpoint} ({weight_source}, epoch={ckpt.get('epoch', '?')}) | "
        f"mode={args.mode} | max_seconds={args.max_seconds} | museval={args.with_museval}"
    )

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
    track_score_maps: List[Dict[str, Dict[str, object]]] = []
    per_track_rows: List[Dict[str, object]] = []
    diag_rows: List[Dict[str, object]] = []
    n_museval_workers = max(1, int(args.museval_workers))
    executor: Optional[concurrent.futures.ProcessPoolExecutor] = (
        concurrent.futures.ProcessPoolExecutor(
            max_workers=n_museval_workers,
            mp_context=multiprocessing.get_context("spawn"),
        )
        if (args.with_museval and museval_available and n_museval_workers > 1)
        else None
    )
    pending_futures: List[concurrent.futures.Future] = []

    def _drain_one_future() -> None:
        fut = pending_futures.pop(0)
        done_tid, rows, err = fut.result()
        if err:
            print(f"  [warn] museval failed on {done_tid}: {err}", flush=True)
        diag_rows.extend(rows)

    t0 = time.perf_counter()
    try:
        for idx, meta in enumerate(tracks, start=1):
            tid = meta["track_id"]
            num_frames = int(meta["num_frames"])
            refs_by_name: Dict[str, torch.Tensor] = {}
            for stem in STEM_NAMES:
                p = data_dir / tid / f"{stem}.{ext}"
                if p.is_file():
                    audio, _ = sf.read(str(p), dtype="float32", always_2d=True)
                    arr = np.ascontiguousarray(audio.T[:2], dtype=np.float32)
                    if arr.shape[0] == 1:
                        arr = np.repeat(arr, 2, axis=0)
                    refs_by_name[stem] = torch.from_numpy(arr[:, :num_frames])
                else:
                    refs_by_name[stem] = torch.zeros((2, num_frames), dtype=torch.float32)

            win_meta: Dict[str, object] = {"start_sec": 0.0, "window_sec": num_frames / float(sr)}
            if args.max_seconds is not None:
                win_samples = min(num_frames, int(round(args.max_seconds * sr)))
                if args.prefer_active_stems:
                    start, win_meta = find_active_window(
                        refs_by_name, win_samples, prefer_stems=args.prefer_active_stems, sample_rate=sr
                    )
                else:
                    start = 0
                    win_meta = {"start_sec": 0.0, "window_sec": win_samples / float(sr)}
                refs_by_name = {s: w[:, start : start + win_samples] for s, w in refs_by_name.items()}

            target_stems = torch.stack([refs_by_name[s] for s in STEM_NAMES], dim=0)  # [6, 2, L]
            mixture = target_stems.sum(dim=0)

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
            out_stems = apply_postproc_modes(pred_stems, mixture)[args.mode]
            est_by_name = {s: out_stems[k] for k, s in enumerate(STEM_NAMES)}

            scores = bsr_score_track(refs_by_name, est_by_name, device)
            track_score_maps.append(scores)
            per_track_rows.append({"track_id": tid, "artist": meta.get("artist"), "window": win_meta, "scores": scores})

            if args.with_museval:
                ref_bsr = torch.stack([refs_by_name[s] for s in BSR_STEMS], dim=0)
                est_bsr = torch.stack([est_by_name[s] for s in BSR_STEMS], dim=0)
                energies = ref_bsr.square().mean(dim=(1, 2))
                active_mask = energies > 1e-10
                active_idx = active_mask.nonzero(as_tuple=False).flatten()
                if active_idx.numel() >= 2:
                    mr_v = diag_mrstft_distance(ref_bsr[active_mask], est_bsr[active_mask], device)
                    active_list = active_idx.tolist()
                    mr_list = [float(v) for v in mr_v.tolist()]
                    if executor is not None:
                        task = (
                            tid,
                            ref_bsr[active_mask].numpy(),
                            est_bsr[active_mask].numpy(),
                            active_list,
                            mr_list,
                            sr,
                            args.bss_window_seconds,
                        )
                        pending_futures.append(executor.submit(_museval_worker, task))
                        while len(pending_futures) >= n_museval_workers:
                            _drain_one_future()
                    elif museval_available:
                        _, rows, err = _museval_worker(
                            (
                                tid,
                                ref_bsr[active_mask].numpy(),
                                est_bsr[active_mask].numpy(),
                                active_list,
                                mr_list,
                                sr,
                                args.bss_window_seconds,
                            )
                        )
                        if err:
                            print(f"  [warn] museval failed on {tid}: {err}", flush=True)
                        diag_rows.extend(rows)
                    else:
                        for loc_i, src_i in enumerate(active_list):
                            diag_rows.append(
                                {
                                    "track_id": tid,
                                    "stem": BSR_STEMS[src_i],
                                    "sdr_db": float("nan"),
                                    "sir_db": float("nan"),
                                    "sar_db": float("nan"),
                                    "mrstft": mr_list[loc_i],
                                }
                            )

            act_sdrs = [float(scores[s]["sdr"]) for s in BSR_STEMS if scores[s]["sdr"] is not None]
            act_mstfts = [float(scores[s]["mstft"]) for s in BSR_STEMS if scores[s]["mstft"] is not None]
            print(
                f"  [{idx:02d}/{len(tracks):02d}] {tid} | active={len(act_sdrs)} "
                f"| mean_sdr={sum(act_sdrs) / max(1, len(act_sdrs)):.3f} dB "
                f"| mean_mstft={sum(act_mstfts) / max(1, len(act_mstfts)):.4f} "
                f"| other_sdr={scores['other']['sdr']} other_mstft={scores['other']['mstft']}",
                flush=True,
            )
            del target_stems, mixture, pred_stems, out_stems
            gc.collect()
            if device.type == "cuda":
                torch.cuda.empty_cache()

        while pending_futures:
            _drain_one_future()
    finally:
        if executor is not None:
            executor.shutdown(wait=True)

    per_stem = bsr_aggregate_scores(track_score_maps)
    acc = bsr_acceptance(per_stem)
    sel_key = bsr_selection_key(per_stem)

    print(f"\n=== bs-roformer-sw_v2 Acceptance Protocol ({args.split}, {len(tracks)} songs, {time.perf_counter() - t0:.1f}s) ===")
    print(f"{'stem':8s} {'n':>3s} {'SDR(dB)':>9s} {'M-STFT':>9s} {'SpecConv':>9s} {'LogMag':>9s} {'SilentRMS':>11s}")
    for stem in BSR_STEMS:
        it = per_stem[stem]
        fmt = lambda v, d=4: "n/a" if v is None else f"{float(v):.{d}f}"
        print(
            f"{stem:8s} {int(it['n_active']):3d} {fmt(it['sdr'], 3):>9s} "
            f"{fmt(it['mstft'], 4):>9s} {fmt(it['spectral_convergence'], 4):>9s} "
            f"{fmt(it['log_magnitude'], 4):>9s} {fmt(it['silent_prediction_rms_mean'], 6):>11s}"
        )
    print(
        f"Mean SDR = {acc['sdr_mean']} dB (min={acc['min_sdr']}, need >= {BSR_SDR_MIN}) | "
        f"Mean M-STFT = {acc['mstft_total']} (max={acc['max_mstft']}, need < {BSR_MSTFT_MAX})"
    )
    print(f"PASSED = {acc['passed']} | selection_key = {sel_key}")
    print(f"Failed SDR (<5.0): {acc['failed_sdr_stems']} | Failed M-STFT (>=1.3): {acc['failed_mstft_stems']}")

    diag_summary: Optional[Dict[str, object]] = None
    if args.with_museval:
        by_stem: Dict[str, Dict[str, object]] = {}
        for stem in BSR_STEMS:
            sel = [r for r in diag_rows if r["stem"] == stem]
            by_stem[stem] = {
                "n": len(sel),
                "median_sdr_db": _finite_median([float(r["sdr_db"]) for r in sel]),
                "median_sir_db": _finite_median([float(r["sir_db"]) for r in sel]),
                "median_sar_db": _finite_median([float(r["sar_db"]) for r in sel]),
                "median_mrstft": _finite_median([float(r["mrstft"]) for r in sel]),
            }
        diag_summary = {
            "per_stem": by_stem,
            "macro_median": {
                "sdr_db": _finite_median([v["median_sdr_db"] for v in by_stem.values() if v["median_sdr_db"] is not None]),  # type: ignore[misc]
                "sir_db": _finite_median([v["median_sir_db"] for v in by_stem.values() if v["median_sir_db"] is not None]),  # type: ignore[misc]
                "sar_db": _finite_median([v["median_sar_db"] for v in by_stem.values() if v["median_sar_db"] is not None]),  # type: ignore[misc]
                "mrstft": _finite_median([v["median_mrstft"] for v in by_stem.values() if v["median_mrstft"] is not None]),  # type: ignore[misc]
            },
        }
        print("\n=== bs-roformer-sw_v2 Diagnostic Suite (museval BSS Eval v4 + 4-FFT MR-STFT) ===")
        print(f"{'stem':8s} {'n':>3s} {'med_SDR':>9s} {'med_SIR':>9s} {'med_SAR':>9s} {'med_MRSTFT':>11s}")
        for stem in BSR_STEMS:
            v = by_stem[stem]
            print(
                f"{stem:8s} {int(v['n']):3d} {str(v['median_sdr_db']):>9s} "
                f"{str(v['median_sir_db']):>9s} {str(v['median_sar_db']):>9s} {str(v['median_mrstft']):>11s}"
            )
        print(f"Macro Median: {diag_summary['macro_median']}")

    if args.output_json:
        out_path = Path(args.output_json)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "protocol": "bs-roformer-sw_v2 (sw-acceptance-v2 + optional evaluate_6stem museval)",
            "split": args.split,
            "mode": args.mode,
            "checkpoint": args.checkpoint,
            "weights": weight_source,
            "max_seconds": args.max_seconds,
            "num_tracks": len(tracks),
            "per_stem": per_stem,
            "acceptance": acc,
            "selection_key": list(sel_key),
            "diagnostic_museval": diag_summary,
            "tracks": per_track_rows,
        }
        out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        print(f"\nSaved bs-roformer-sw_v2 protocol report -> {out_path}")


if __name__ == "__main__":
    main()
