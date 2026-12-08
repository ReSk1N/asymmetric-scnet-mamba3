"""Loss functions for 6-stem music source separation.

Combines:
  1. MDX 2021 SDR loss:
         SDR = 10 * log10((sum(ref^2) + 1e-7) / (sum((ref - est)^2) + 1e-7))
         L_SDR = -SDR
  2. Official `auraloss==0.4.0` default `MultiResolutionSTFTLoss`
     (Parallel WaveGAN, ICASSP 2020), evaluated safely on active stems because
     `auraloss`'s `SpectralConvergenceLoss` divides by `||y_mag||_F` without an
     epsilon stabilizer.
"""

from __future__ import annotations

from typing import Dict, Tuple, Union

import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    from auraloss.freq import MultiResolutionSTFTLoss as _AuralossMRSTFT
except ImportError as exc:  # pragma: no cover
    _AuralossMRSTFT = None
    _AURALOSS_IMPORT_ERROR = exc
else:
    _AURALOSS_IMPORT_ERROR = None

from .metrics import MDX2021_EPS, mdx2021_sdr


class SixStemLoss(nn.Module):
    """Weighted MDX-2021 SDR loss + `auraloss==0.4.0` default Multi-Resolution STFT loss."""

    def __init__(
        self,
        sdr_weight: float = 0.1,
        mstft_weight: float = 1.0,
        mix_consistency_weight: float = 0.0,
        stem_weights: Tuple[float, ...] = (1.0, 1.0, 1.0, 1.4, 1.4, 1.0),
        silence_energy_threshold: float = 1e-7,
        silence_ref: float = 1e-3,
        eps: float = MDX2021_EPS,
    ) -> None:
        super().__init__()
        if _AuralossMRSTFT is None:
            raise ImportError(
                "auraloss==0.4.0 is required for SixStemLoss. "
                "Install it with: pip install auraloss==0.4.0"
            ) from _AURALOSS_IMPORT_ERROR

        self.sdr_weight = float(sdr_weight)
        self.mstft_weight = float(mstft_weight)
        self.mix_consistency_weight = float(mix_consistency_weight)
        self.silence_energy_threshold = float(silence_energy_threshold)
        self.silence_ref = float(silence_ref)
        self.eps = float(eps)

        # Official auraloss 0.4.0 default MultiResolutionSTFTLoss (Parallel WaveGAN, ICASSP 2020)
        self.mstft = _AuralossMRSTFT()
        self.register_buffer("stem_weights", torch.tensor(stem_weights, dtype=torch.float32), persistent=False)

    def _sdr_loss(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        """Weighted negative MDX-2021 SDR on active stems + bounded silence penalty on silent stems.

        On silent stems (`ref == 0`), evaluating `-log((0 + 1e-7) / (||est||^2 + 1e-7))`
        has a gradient proportional to `1 / ||est||` that explodes as `est -> 0`,
        saturating gradient clipping and starving `mstft` and active stems. Instead,
        inactive slots use `10 * log10(1 + mean(est^2) / silence_ref)` whose gradient
        vanishes smoothly as `est -> 0`, while active stems keep exact MDX-2021 SDR.
        """
        ref_energy = target.pow(2).sum(dim=(-2, -1))  # [B, K]
        is_active = ref_energy > self.silence_energy_threshold

        # Replace inactive targets with ones before calling mdx2021_sdr so autograd's
        # unselected branch never produces a 1/||est|| or 0*inf gradient.
        safe_ref = torch.where(is_active[:, :, None, None], target, torch.ones_like(target))
        active_neg_sdr = -mdx2021_sdr(pred, safe_ref, eps=self.eps)  # [B, K]

        pred_power = pred.pow(2).mean(dim=(-2, -1))  # [B, K]
        silent_loss = 10.0 * torch.log10(1.0 + pred_power / self.silence_ref)

        per_stem_loss = torch.where(is_active, active_neg_sdr, silent_loss)  # [B, K]
        w = self.stem_weights.view(1, -1)
        return (per_stem_loss * w).sum(dim=1).mean() / w.sum()

    def _mstft_loss(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        """Weighted `auraloss` default M-STFT loss across active stems in `[B, K, C, L]`.

        Silent stems (`sum(ref^2) <= silence_energy_threshold`) are skipped for
        `auraloss.freq.MultiResolutionSTFTLoss` because its SpectralConvergenceLoss
        divides by `torch.norm(y_mag, p="fro")` without an epsilon floor; silent
        stems are still directly penalized to zero by the MDX-2021 SDR term.
        """
        ref_energy = target.pow(2).sum(dim=(-2, -1))  # [B, K]
        total_loss = pred.new_tensor(0.0)
        total_weight = pred.new_tensor(0.0)

        for k in range(pred.shape[1]):
            active = ref_energy[:, k] > self.silence_energy_threshold
            if not bool(active.any()):
                continue
            stem_loss = self.mstft(pred[active, k], target[active, k])
            wk = self.stem_weights[k]
            total_loss = total_loss + wk * stem_loss
            total_weight = total_weight + wk

        if float(total_weight.item()) <= 0.0:
            return pred.new_tensor(0.0)
        return total_loss / total_weight

    def forward(
        self,
        pred_stems: torch.Tensor,
        target_stems: torch.Tensor,
        return_components: bool = False,
    ) -> Union[torch.Tensor, Tuple[torch.Tensor, Dict[str, float]]]:
        """Compute weighted MDX-2021 SDR + auraloss M-STFT loss on `[B, 6, 2, L]`."""
        with torch.amp.autocast(device_type=pred_stems.device.type, enabled=False):
            pred = pred_stems.float()
            target = target_stems.float()

            sdr_loss = self._sdr_loss(pred, target)
            mstft_loss = self._mstft_loss(pred, target)

            if self.mix_consistency_weight > 0.0:
                mix_loss = F.l1_loss(pred.sum(dim=1), target.sum(dim=1))
            else:
                mix_loss = pred.new_tensor(0.0)

            total = (
                self.sdr_weight * sdr_loss
                + self.mstft_weight * mstft_loss
                + self.mix_consistency_weight * mix_loss
            )

        if return_components:
            return total, {
                "loss": float(total.detach().item()),
                "sdr_loss": float(sdr_loss.detach().item()),
                "mstft_loss": float(mstft_loss.detach().item()),
                "mix_loss": float(mix_loss.detach().item()),
            }
        return total
