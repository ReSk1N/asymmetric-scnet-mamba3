"""Evaluation metrics for 6-stem music source separation (MDX 2021 SDR)."""

from __future__ import annotations

from typing import Dict, Optional, Sequence

import torch

from .constants import STEM_NAMES

MDX2021_EPS: float = 1e-7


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


@torch.no_grad()
def compute_sdr_per_stem(
    pred_stems: torch.Tensor,
    target_stems: torch.Tensor,
    stem_names: Sequence[str] = STEM_NAMES,
    silence_energy_threshold: float = 1e-7,
    eps: float = MDX2021_EPS,
) -> Dict[str, Optional[float]]:
    """Compute batch-averaged MDX 2021 SDR (dB) per stem, skipping silent targets.

    Args:
        pred_stems: Predicted waveforms `[B, K, C, L]`.
        target_stems: Reference waveforms `[B, K, C, L]`.
        stem_names: Names matching the `K` axis.
        silence_energy_threshold: Minimum `sum(ref^2)` to include a sample in mean SDR.
        eps: Numerical stabilizer (`1e-7` per MDX 2021).

    Returns:
        Mapping from stem name to mean SDR in dB (or `None` if all targets in the
        batch are silent for that stem).
    """
    pred = pred_stems.detach().float()
    target = target_stems.detach().float()
    if pred.shape != target.shape:
        raise ValueError(f"Shape mismatch: pred {tuple(pred.shape)} vs target {tuple(target.shape)}")

    sdr_all = mdx2021_sdr(pred, target, eps=eps)  # [B, K]
    ref_energy = target.pow(2).sum(dim=(-2, -1))  # [B, K]

    results: Dict[str, Optional[float]] = {}
    for k, name in enumerate(stem_names):
        valid = ref_energy[:, k] > silence_energy_threshold
        if not bool(valid.any()):
            results[name] = None
            continue
        results[name] = float(sdr_all[valid, k].mean().item())

    return results
