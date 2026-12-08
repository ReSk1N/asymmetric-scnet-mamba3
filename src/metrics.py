"""Evaluation metrics for 6-stem music source separation."""

from __future__ import annotations

from typing import Dict, Optional, Sequence

import torch

from .constants import STEM_NAMES


@torch.no_grad()
def compute_sdr_per_stem(
    pred_stems: torch.Tensor,
    target_stems: torch.Tensor,
    stem_names: Sequence[str] = STEM_NAMES,
    energy_threshold: float = 1e-6,
    eps: float = 1e-8,
) -> Dict[str, Optional[float]]:
    """Compute batch-averaged chunk SDR (dB) per stem, skipping silent targets.

    Args:
        pred_stems: Predicted waveforms `[B, K, C, L]`.
        target_stems: Reference waveforms `[B, K, C, L]`.
        stem_names: Names matching the `K` axis.
        energy_threshold: Minimum mean-square target energy to include an item.
        eps: Numerical stabilizer inside the SDR ratio.

    Returns:
        Mapping from stem name to mean SDR in dB (or `None` if all items in
        the batch had silent reference targets for that stem).
    """
    pred = pred_stems.detach().float()
    target = target_stems.detach().float()
    if pred.shape != target.shape:
        raise ValueError(f"Shape mismatch: pred {tuple(pred.shape)} vs target {tuple(target.shape)}")

    results: Dict[str, Optional[float]] = {}
    for k, name in enumerate(stem_names):
        t = target[:, k]  # [B, C, L]
        p = pred[:, k]
        sig_energy = t.pow(2).mean(dim=(1, 2))  # [B]
        valid = sig_energy > energy_threshold
        if not bool(valid.any()):
            results[name] = None
            continue

        num = t[valid].pow(2).sum(dim=(1, 2))
        den = (t[valid] - p[valid]).pow(2).sum(dim=(1, 2)) + eps
        sdr = 10.0 * torch.log10((num + eps) / den)
        results[name] = float(sdr.mean().item())

    return results
