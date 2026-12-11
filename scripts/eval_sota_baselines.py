"""Unified SOTA 6-stem benchmark evaluator on the artist-disjoint MoisesDB test split.

Evaluates external SOTA 6-stem models under the EXACT same metrics used for
AsymmetricSCNet6 (`eval_bsroformer_protocol.py` + `auraloss==0.4.0` M-STFT):
  - `htdemucs_6s`: Meta Research Hybrid Transformer Demucs 6-stem
  - `bs_roformer_sw`: 6-stem Band-Split RoFormer-SW (`lumabeat/bs-roformer-sw`
    fp16 safetensors + `ZFTurbo/Music-Source-Separation-Training` BSRoformer)
  - `separated_dir`: Any pre-separated stem folder (`<dir>/<track_id>/<stem>.wav`)
    such as Banquet (`kwatcharasupat/query-bandit`) outputs!

Reports:
  1. Exact `bs-roformer-sw_v2` Acceptance Suite (`SDR Mean`, `Accept M-STFT`,
     `SpecConv`, `LogMag`, `SilentRMS`, 12-criterion Pass/Fail & `selection_key`)
  2. Official `auraloss==0.4.0` M-STFT Mean per stem
  3. Optional `--with-museval` Diagnostic Suite (`museval` BSS Eval v4 1.0s
     median SDR/SIR/SAR + 4-FFT stereo MR-STFT, spawn-parallelized across CPUs)

Example:
    python scripts/eval_sota_baselines.py \
        --model htdemucs_6s \
        --data-dir /content/moisesdb_6stem \
        --split test --with-museval --museval-workers 4 \
        --output-json /content/drive/MyDrive/scnet_runs/sota_benchmarks/htdemucs_6s_test.json
"""

from __future__ import annotations

import argparse
import concurrent.futures
import gc
import json
import math
import multiprocessing
import os
import statistics
import sys
import time
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple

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

from scripts.eval_bsroformer_protocol import (
    BSR_MSTFT_MAX,
    BSR_SDR_MIN,
    BSR_STEMS,
    _finite_median,
    _museval_worker,
    bsr_acceptance,
    bsr_aggregate_scores,
    bsr_score_track,
    bsr_selection_key,
    diag_mrstft_distance,
)
from src.constants import SAMPLE_RATE, STEM_NAMES
from src.metrics import ACTIVE_MS_THRESHOLD


# ---------------------------------------------------------------------------
# Model Separators (each returns Dict[str, torch.Tensor] of [2, L] CPU fp32)
# ---------------------------------------------------------------------------


def build_htdemucs_6s_separator(
    device: torch.device,
    shifts: int = 1,
    overlap: float = 0.25,
) -> Tuple[str, Callable[[torch.Tensor, str], Dict[str, torch.Tensor]]]:
    from demucs.apply import apply_model
    from demucs.pretrained import get_model

    model = get_model("htdemucs_6s").to(device).eval()
    src_order = list(model.sources)
    print(f"Loaded HTDemucs-6s (sources={src_order}, shifts={shifts}, overlap={overlap}) on {device}")

    @torch.inference_mode()
    def _separate(mixture: torch.Tensor, _tid: str) -> Dict[str, torch.Tensor]:
        ref = mixture.mean(dim=0)
        mean = ref.mean()
        std = ref.std().clamp_min(1e-8)
        norm = (mixture - mean) / std
        sources = apply_model(
            model,
            norm.unsqueeze(0),
            device=device,
            shifts=shifts,
            split=True,
            overlap=overlap,
            progress=False,
        )[0].float().cpu()
        sources = sources * std + mean
        return {name: sources[src_order.index(name)] for name in STEM_NAMES}

    return "htdemucs_6s", _separate


def build_bs_roformer_sw_separator(
    device: torch.device,
    msst_dir: Path,
    cache_dir: Path,
    chunk_size_override: Optional[int] = None,
    num_overlap_override: Optional[int] = None,
) -> Tuple[str, Callable[[torch.Tensor, str], Dict[str, torch.Tensor]]]:
    from huggingface_hub import hf_hub_download
    from safetensors.torch import load_file

    msst_dir = msst_dir.resolve()
    if not msst_dir.is_dir():
        raise FileNotFoundError(
            f"MSST repo not found at {msst_dir}. Clone it with:\n"
            f"  git clone https://github.com/ZFTurbo/Music-Source-Separation-Training {msst_dir}"
        )
    if str(msst_dir) not in sys.path:
        sys.path.insert(0, str(msst_dir))

    from models.bs_roformer.bs_roformer import BSRoformer  # type: ignore[import-not-found]

    cache_dir.mkdir(parents=True, exist_ok=True)
    cfg_path = Path(
        hf_hub_download(
            repo_id="lumabeat/bs-roformer-sw",
            filename="bs_roformer_sw_config.json",
            local_dir=str(cache_dir),
        )
    )
    weights_path = Path(
        hf_hub_download(
            repo_id="lumabeat/bs-roformer-sw",
            filename="bs_roformer_sw.safetensors",
            local_dir=str(cache_dir),
        )
    )
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    instruments: List[str] = list(cfg["instruments"])
    chunk_size = int(chunk_size_override or cfg.get("chunk_size", 588800))
    num_overlap = int(num_overlap_override or cfg.get("num_overlap", 2))

    model = BSRoformer(
        dim=int(cfg["dim"]),
        depth=int(cfg["depth"]),
        stereo=bool(cfg["stereo"]),
        num_stems=int(cfg["num_stems"]),
        time_transformer_depth=int(cfg["time_transformer_depth"]),
        freq_transformer_depth=int(cfg["freq_transformer_depth"]),
        linear_transformer_depth=int(cfg.get("linear_transformer_depth", 0)),
        freqs_per_bands=tuple(int(x) for x in cfg["freqs_per_bands"]),
        dim_head=int(cfg["dim_head"]),
        heads=int(cfg["heads"]),
        stft_n_fft=int(cfg["stft_n_fft"]),
        stft_hop_length=int(cfg["stft_hop_length"]),
        stft_win_length=int(cfg["stft_win_length"]),
        stft_normalized=bool(cfg.get("stft_normalized", False)),
        zero_dc=bool(cfg.get("zero_dc", True)),
        mask_estimator_depth=int(cfg.get("mask_estimator_depth", 2)),
        mlp_expansion_factor=int(cfg.get("mlp_expansion_factor", 4)),
        flash_attn=True,
    )

    state = load_file(str(weights_path), device="cpu")
    # Float16 conversion omits deterministic rotary frequencies; restore only those buffers
    for key, value in model.state_dict().items():
        if key.endswith(".rotary_embed.freqs") and key not in state:
            state[key] = value
    model.load_state_dict(state, strict=True)
    model = model.to(device).eval()
    n_params = sum(p.numel() for p in model.parameters()) / 1e6
    print(
        f"Loaded BS-RoFormer-SW ({n_params:.2f}M params, instruments={instruments}, "
        f"chunk_size={chunk_size}, overlap={num_overlap}) on {device}"
    )

    @torch.inference_mode()
    def _separate(mixture: torch.Tensor, _tid: str) -> Dict[str, torch.Tensor]:
        mix = mixture.detach().float().cpu()
        step = max(1, chunk_size // num_overlap)
        border = chunk_size - step
        length = mix.shape[-1]
        padded = length > 2 * border and border > 0
        if padded:
            mix = F.pad(mix, (border, border), mode="reflect")
        fade = chunk_size // 10
        window = torch.ones(chunk_size, dtype=torch.float32)
        window[:fade] = torch.linspace(0.0, 1.0, fade)
        window[-fade:] = torch.linspace(1.0, 0.0, fade)

        result = torch.zeros((len(instruments), 2, mix.shape[-1]), dtype=torch.float32)
        counter = torch.zeros((mix.shape[-1],), dtype=torch.float32)
        for start in range(0, mix.shape[-1], step):
            chunk = mix[:, start : start + chunk_size]
            valid = chunk.shape[-1]
            if valid < chunk_size:
                mode = "reflect" if valid > chunk_size // 2 else "constant"
                chunk = F.pad(chunk, (0, chunk_size - valid), mode=mode)
            pred = model(chunk.unsqueeze(0).to(device))[0, ..., :valid].float().cpu()
            weights = window.clone()
            if start == 0:
                weights[:fade] = 1.0
            if start + valid >= mix.shape[-1]:
                weights[-fade:] = 1.0
            result[..., start : start + valid] += pred * weights[:valid]
            counter[start : start + valid] += weights[:valid]
        result /= counter.clamp_min(1e-8)
        if padded:
            result = result[..., border:-border]
        return {name: result[instruments.index(name)] for name in STEM_NAMES}

    return "bs_roformer_sw", _separate


def build_separated_dir_loader(
    separated_dir: Path,
    model_label: str,
) -> Tuple[str, Callable[[torch.Tensor, str], Dict[str, torch.Tensor]]]:
    sep_root = separated_dir.resolve()
    if not sep_root.is_dir():
        raise FileNotFoundError(f"--separated-dir not found: {sep_root}")
    print(f"Scoring pre-separated stems from {sep_root} as model={model_label!r}")

    def _load(mixture: torch.Tensor, tid: str) -> Dict[str, torch.Tensor]:
        length = mixture.shape[-1]
        out: Dict[str, torch.Tensor] = {}
        tdir = sep_root / tid
        for stem in STEM_NAMES:
            found: Optional[Path] = None
            for ext in (".wav", ".flac"):
                cand = tdir / f"{stem}{ext}"
                if cand.is_file():
                    found = cand
                    break
            if found is None:
                out[stem] = torch.zeros((2, length), dtype=torch.float32)
                continue
            audio, _ = sf.read(str(found), dtype="float32", always_2d=True)
            arr = np.ascontiguousarray(audio.T[:2], dtype=np.float32)
            if arr.shape[0] == 1:
                arr = np.repeat(arr, 2, axis=0)
            wav = torch.from_numpy(arr)
            if wav.shape[-1] < length:
                wav = F.pad(wav, (0, length - wav.shape[-1]))
            else:
                wav = wav[:, :length]
            out[stem] = wav
        return out

    return model_label, _load


@torch.no_grad()
def _compute_auraloss(
    est_stem: torch.Tensor,
    ref_stem: torch.Tensor,
    auraloss_fn: Optional[torch.nn.Module],
    device: torch.device,
) -> Optional[float]:
    if auraloss_fn is None:
        return None

    def _run(dev: torch.device) -> float:
        e = est_stem.to(dev, dtype=torch.float32).unsqueeze(0)
        r = ref_stem.to(dev, dtype=torch.float32).unsqueeze(0)
        return float(auraloss_fn.to(dev)(e, r).item())

    try:
        return _run(device)
    except torch.cuda.OutOfMemoryError:
        torch.cuda.empty_cache()
        return _run(torch.device("cpu"))


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Unified SOTA 6-stem benchmark on MoisesDB test split.")
    p.add_argument(
        "--model",
        type=str,
        required=True,
        choices=["htdemucs_6s", "bs_roformer_sw", "separated_dir"],
    )
    p.add_argument("--data-dir", type=str, required=True, help="Pre-packed MoisesDB 6-stem directory.")
    p.add_argument("--split", type=str, default="test", choices=["val", "test", "train"])
    p.add_argument("--max-tracks", type=int, default=None)
    p.add_argument("--shifts", type=int, default=1, help="HTDemucs shifts (default 1).")
    p.add_argument("--overlap", type=float, default=0.25, help="HTDemucs overlap (default 0.25).")
    p.add_argument("--msst-dir", type=str, default="/content/MSST", help="Cloned ZFTurbo MSST repo for BS-RoFormer-SW.")
    p.add_argument("--cache-dir", type=str, default="/content/sota_cache", help="HuggingFace cache dir.")
    p.add_argument("--separated-dir", type=str, default=None, help="Pre-separated stems dir for --model separated_dir.")
    p.add_argument("--model-label", type=str, default="custom", help="Display label for --model separated_dir.")
    p.add_argument("--with-museval", action="store_true", help="Also run museval BSS Eval v4 + 4-FFT stereo MR-STFT.")
    p.add_argument("--museval-workers", type=int, default=min(4, max(1, (os.cpu_count() or 2) // 2)))
    p.add_argument("--bss-window-seconds", type=float, default=1.0)
    p.add_argument("--output-json", type=str, default=None)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    museval_available = False
    if args.with_museval:
        try:
            import museval  # noqa: F401

            museval_available = True
        except Exception as exc:
            print(f"[warn] museval unavailable ({exc}); will compute 4-FFT MR-STFT only.")

    if args.model == "htdemucs_6s":
        model_name, separator = build_htdemucs_6s_separator(device, shifts=args.shifts, overlap=args.overlap)
    elif args.model == "bs_roformer_sw":
        model_name, separator = build_bs_roformer_sw_separator(
            device, msst_dir=Path(args.msst_dir), cache_dir=Path(args.cache_dir)
        )
    else:
        if not args.separated_dir:
            raise SystemExit("--separated-dir is required for --model separated_dir")
        model_name, separator = build_separated_dir_loader(Path(args.separated_dir), args.model_label)

    data_dir = Path(args.data_dir)
    manifest = json.loads((data_dir / "manifest.json").read_text(encoding="utf-8"))
    ext = manifest.get("format", "flac")
    sr = int(manifest.get("sample_rate", SAMPLE_RATE))
    tracks = [t for t in manifest["tracks"] if t.get("split") == args.split]
    if args.max_tracks is not None:
        tracks = tracks[: args.max_tracks]
    if not tracks:
        raise SystemExit(f"No tracks found for split={args.split!r}")

    auraloss_fn = _AuralossMRSTFT().to(device) if _AuralossMRSTFT is not None else None
    track_score_maps: List[Dict[str, Dict[str, object]]] = []
    per_track_rows: List[Dict[str, object]] = []
    aur_by_stem: Dict[str, List[float]] = {s: [] for s in BSR_STEMS}
    sdr_med_by_stem: Dict[str, List[float]] = {s: [] for s in BSR_STEMS}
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
            tid = str(meta["track_id"])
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

            mixture = torch.stack([refs_by_name[s] for s in STEM_NAMES], dim=0).sum(dim=0)
            est_by_name = separator(mixture, tid)

            scores = bsr_score_track(refs_by_name, est_by_name, device)
            track_score_maps.append(scores)
            t_aur: Dict[str, Optional[float]] = {}
            for stem in BSR_STEMS:
                if scores[stem]["sdr"] is not None:
                    sdr_med_by_stem[stem].append(float(scores[stem]["sdr"]))
                ms_k = float(refs_by_name[stem].pow(2).mean().item())
                if scores[stem]["active"] and ms_k > ACTIVE_MS_THRESHOLD:
                    av = _compute_auraloss(est_by_name[stem], refs_by_name[stem], auraloss_fn, device)
                    t_aur[stem] = round(av, 4) if av is not None else None
                    if av is not None:
                        aur_by_stem[stem].append(av)
                else:
                    t_aur[stem] = None

            per_track_rows.append(
                {
                    "track_id": tid,
                    "artist": meta.get("artist"),
                    "scores": scores,
                    "auraloss_mstft": t_aur,
                }
            )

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
            o_sdr = scores["other"]["sdr"]
            o_m = scores["other"]["mstft"]
            o_sdr_s = f"{float(o_sdr):.2f}" if o_sdr is not None else "None"
            o_m_s = f"{float(o_m):.3f}" if o_m is not None else "None"
            print(
                f"  [{idx:02d}/{len(tracks):02d}] {tid} | active={len(act_sdrs)} "
                f"| mean_sdr={sum(act_sdrs) / max(1, len(act_sdrs)):.3f} dB "
                f"| mean_mstft={sum(act_mstfts) / max(1, len(act_mstfts)):.4f} "
                f"| other_sdr={o_sdr_s} other_mstft={o_m_s}",
                flush=True,
            )
            del mixture, est_by_name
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
    aur_mean = {
        s: (round(sum(aur_by_stem[s]) / len(aur_by_stem[s]), 4) if aur_by_stem[s] else None)
        for s in BSR_STEMS
    }
    sdr_median = {
        s: (round(statistics.median(sdr_med_by_stem[s]), 3) if sdr_med_by_stem[s] else None)
        for s in BSR_STEMS
    }
    valid_aur = [v for v in aur_mean.values() if v is not None]
    valid_med = [v for v in sdr_median.values() if v is not None]

    print(
        f"\n=== SOTA Benchmark: {model_name} ({args.split}, {len(tracks)} songs, {time.perf_counter() - t0:.1f}s) ==="
    )
    print(
        f"{'stem':8s} {'n':>3s} {'SDR_Mean':>9s} {'SDR_Med':>9s} "
        f"{'AccMSTFT':>9s} {'SpecConv':>9s} {'LogMag':>9s} {'Auraloss':>9s} {'SilentRMS':>11s}"
    )
    for stem in BSR_STEMS:
        it = per_stem[stem]
        fmt = lambda v, d=4: "n/a" if v is None else f"{float(v):.{d}f}"
        print(
            f"{stem:8s} {int(it['n_active']):3d} {fmt(it['sdr'], 3):>9s} {fmt(sdr_median[stem], 3):>9s} "
            f"{fmt(it['mstft'], 4):>9s} {fmt(it['spectral_convergence'], 4):>9s} "
            f"{fmt(it['log_magnitude'], 4):>9s} {fmt(aur_mean[stem], 4):>9s} "
            f"{fmt(it['silent_prediction_rms_mean'], 6):>11s}"
        )
    print(
        f"Mean SDR = {acc['sdr_mean']} dB (Median Avg = {round(sum(valid_med)/len(valid_med), 3) if valid_med else None} dB, "
        f"min={acc['min_sdr']}, need >= {BSR_SDR_MIN})"
    )
    print(
        f"Mean Accept M-STFT = {acc['mstft_total']} (max={acc['max_mstft']}, need < {BSR_MSTFT_MAX}) | "
        f"Mean Auraloss M-STFT = {round(sum(valid_aur)/len(valid_aur), 4) if valid_aur else None}"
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
        print("\n=== Diagnostic Suite (museval BSS Eval v4 + 4-FFT Stereo MR-STFT) ===")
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
            "model": model_name,
            "split": args.split,
            "num_tracks": len(tracks),
            "per_stem": per_stem,
            "sdr_median_db": sdr_median,
            "auraloss_mstft_mean": aur_mean,
            "acceptance": acc,
            "selection_key": list(sel_key),
            "diagnostic_museval": diag_summary,
            "tracks": per_track_rows,
        }
        out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        print(f"\nSaved SOTA benchmark report -> {out_path}")


if __name__ == "__main__":
    main()
