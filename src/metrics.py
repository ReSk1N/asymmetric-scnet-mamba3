"""Evaluation metrics for 6-stem music source separation.

Includes:
  - Exact MDX 2021 Challenge SDR (`mdx2021_sdr`)
  - Exact `bs-roformer-sw_v2` acceptance M-STFT (`acceptance_mstft_parts`)
  - Per-stem acceptance check & `selection_key` (SDR >= 5.0 dB & M-STFT < 1.3 per stem)
"""

from __future__ import annotations

import math
from typing import Dict, Optional, Sequence, Tuple

import torch

from .constants import STEM_NAMES

MDX2021_EPS: float = 1e-7
# Duration-invariant mean-square power gate: 1e-6 == (1e-3)^2 == -60 dBFS RMS.
# Rejects 16-bit PCM quantization dither (-90 dBFS) and inaudible mic hiss (-70 dBFS).
ACTIVE_MS_THRESHOLD: float = 1e-6

ACCEPTANCE_FFT_SIZES: Tuple[int, ...] = (512, 1024, 2048)
ACCEPTANCE_HOP_SIZES: Tuple[int, ...] = (128, 256, 512)
ACCEPTANCE_SDR_MIN: float = 5.0
ACCEPTANCE_MSTFT_MAX: float = 1.3
ACCEPTANCE_ACTIVE_RMS: float = 1e-4


def mdx2021_sdr(
    est: torch.Tensor,
    ref: torch.Tensor,
    eps: float = MDX2021_EPS,
) -> torch.Tensor:
    """Exact MDX 2021 Challenge SDR in dB:

        SDR = 10 * log10((sum(ref^2) + 1e-7) / (sum((ref - est)^2) + 1e-7))

    Sums over the last two dimensions `(channels, samples)`.
    """
    est_f = est.float()
    ref_f = ref.float()
    num = ref_f.pow(2).sum(dim=(-2, -1)) + eps
    den = (ref_f - est_f).pow(2).sum(dim=(-2, -1)) + eps
    return 10.0 * torch.log10(num / den)


def acceptance_mstft_parts(
    ref: torch.Tensor,
    est: torch.Tensor,
    fft_sizes: Sequence[int] = ACCEPTANCE_FFT_SIZES,
    hop_sizes: Sequence[int] = ACCEPTANCE_HOP_SIZES,
    mag_floor: float = 1e-8,
) -> Dict[str, torch.Tensor]:
    """Differentiable `bs-roformer-sw_v2` acceptance M-STFT (`[..., channels, samples]`).

    Mono-averages stereo channels (`mean(-2)`) before STFT and computes
    `spectral_convergence + log_magnitude` across `(512, 1024, 2048)` FFTs.
    Uses smooth `sqrt(re^2 + im^2 + 1e-16)` to avoid 0/0 complex-modulus NaNs.
    """
    ref_m = ref.float().mean(dim=-2)
    est_m = est.float().mean(dim=-2)
    if ref_m.shape != est_m.shape:
        raise ValueError(f"reference {tuple(ref_m.shape)} and estimate {tuple(est_m.shape)} shapes differ")

    lead_shape = ref_m.shape[:-1]
    ref_flat = ref_m.reshape(-1, ref_m.shape[-1])
    est_flat = est_m.reshape(-1, est_m.shape[-1])

    sc_list = []
    log_list = []
    for size, hop in zip(fft_sizes, hop_sizes):
        window = torch.hann_window(size, device=ref_flat.device, dtype=torch.float32)
        r_c = torch.stft(ref_flat, size, hop, size, window, center=True, normalized=False, return_complex=True)
        e_c = torch.stft(est_flat, size, hop, size, window, center=True, normalized=False, return_complex=True)
        r = torch.sqrt(r_c.real.square() + r_c.imag.square() + 1e-16).clamp_min(mag_floor)
        e = torch.sqrt(e_c.real.square() + e_c.imag.square() + 1e-16).clamp_min(mag_floor)
        sc_list.append(
            torch.sqrt((e - r).square().sum(dim=(-2, -1)) + 1e-16)
            / torch.sqrt(r.square().sum(dim=(-2, -1)) + 1e-16).clamp_min(mag_floor)
        )
        log_list.append((r.log() - e.log()).abs().mean(dim=(-2, -1)))

    sc = torch.stack(sc_list, dim=-1)
    logmag = torch.stack(log_list, dim=-1)
    return {
        "mstft": (sc + logmag).mean(dim=-1).reshape(lead_shape),
        "spectral_convergence": sc.mean(dim=-1).reshape(lead_shape),
        "log_magnitude": logmag.mean(dim=-1).reshape(lead_shape),
    }


def acceptance_report(
    stem_sdrs: Dict[str, Optional[float]],
    stem_mstfts: Dict[str, Optional[float]],
    stems: Sequence[str] = STEM_NAMES,
    sdr_min: float = ACCEPTANCE_SDR_MIN,
    mstft_max: float = ACCEPTANCE_MSTFT_MAX,
) -> Dict[str, object]:
    """Evaluate per-stem acceptance criteria (all 6 stems SDR >= 5.0 & M-STFT < 1.3)."""
    present = [
        s
        for s in stems
        if isinstance(stem_sdrs.get(s), (int, float))
        and isinstance(stem_mstfts.get(s), (int, float))
        and math.isfinite(float(stem_sdrs[s]))  # type: ignore[arg-type]
        and math.isfinite(float(stem_mstfts[s]))  # type: ignore[arg-type]
    ]
    complete = len(present) == len(stems)
    sd = [float(stem_sdrs[s]) for s in present]  # type: ignore[arg-type]
    ms = [float(stem_mstfts[s]) for s in present]  # type: ignore[arg-type]
    sdr_ok = complete and min(sd) >= sdr_min
    mstft_ok = complete and max(ms) < mstft_max
    return {
        "complete": complete,
        "sdr_mean": round(sum(sd) / len(sd), 3) if sd else None,
        "min_sdr": round(min(sd), 3) if sd else None,
        "mstft_mean": round(sum(ms) / len(ms), 4) if ms else None,
        "max_mstft": round(max(ms), 4) if ms else None,
        "failed_sdr_stems": [s for s in present if float(stem_sdrs[s]) < sdr_min],  # type: ignore[arg-type]
        "failed_mstft_stems": [s for s in present if float(stem_mstfts[s]) >= mstft_max],  # type: ignore[arg-type]
        "passed": bool(sdr_ok and mstft_ok),
    }


def acceptance_selection_key(
    stem_sdrs: Dict[str, Optional[float]],
    stem_mstfts: Dict[str, Optional[float]],
    stems: Sequence[str] = STEM_NAMES,
    sdr_min: float = ACCEPTANCE_SDR_MIN,
    mstft_max: float = ACCEPTANCE_MSTFT_MAX,
) -> Tuple[int, float, float, float]:
    """Higher is better: (passed, -worst_normalized_deficit, -sum_deficits, -mean_mstft)."""
    rep = acceptance_report(stem_sdrs, stem_mstfts, stems=stems, sdr_min=sdr_min, mstft_max=mstft_max)
    if not rep["complete"]:
        return (0, -1e30, -1e30, -1e30)
    deficits = [max(0.0, (sdr_min - float(stem_sdrs[s])) / sdr_min) for s in stems]  # type: ignore[arg-type]
    deficits.extend(max(0.0, (float(stem_mstfts[s]) - mstft_max) / mstft_max) for s in stems)  # type: ignore[arg-type]
    mstft_mean = float(rep["mstft_mean"]) if rep["mstft_mean"] is not None else 1e30
    return (int(bool(rep["passed"])), -max(deficits), -sum(deficits), -mstft_mean)


@torch.no_grad()
def compute_sdr_per_stem(
    pred_stems: torch.Tensor,
    target_stems: torch.Tensor,
    stem_names: Sequence[str] = STEM_NAMES,
    active_ms_threshold: float = ACTIVE_MS_THRESHOLD,
    eps: float = MDX2021_EPS,
) -> Dict[str, Optional[float]]:
    """Compute batch-averaged MDX 2021 SDR (dB) per stem on audible chunks (`RMS > -60 dBFS`)."""
    pred = pred_stems.detach().float()
    target = target_stems.detach().float()
    if pred.shape != target.shape:
        raise ValueError(f"Shape mismatch: pred {tuple(pred.shape)} vs target {tuple(target.shape)}")

    sdr_all = mdx2021_sdr(pred, target, eps=eps)  # [B, K]
    ref_ms = target.pow(2).mean(dim=(-2, -1))  # [B, K]

    results: Dict[str, Optional[float]] = {}
    for k, name in enumerate(stem_names):
        valid = ref_ms[:, k] > active_ms_threshold
        if not bool(valid.any()):
            results[name] = None
            continue
        results[name] = float(sdr_all[valid, k].mean().item())

    return results
