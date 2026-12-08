"""Loss functions for 6-stem music source separation.

Combines:
  1. Exact MDX 2021 SDR loss on audible stems (`RMS > -60 dBFS`):
         SDR = 10 * log10((sum(ref^2) + 1e-7) / (sum((ref - est)^2) + 1e-7))
         L_SDR = -SDR
     and a smooth bounded silence penalty on silent / mic-bleed stems
     (`RMS <= -60 dBFS`) so 16-bit dither or quiet bleed never causes
     `1 / ||est||` gradient explosions.
  2. Official `auraloss==0.4.0` default `MultiResolutionSTFTLoss`
     (Parallel WaveGAN, ICASSP 2020), evaluated per-sample on audible stems
     (`RMS > -60 dBFS`) so near-silent dither/bleed never divides by a near-zero
     `||Y||_F` inside `auraloss`'s epsilon-free `SpectralConvergenceLoss`, and
     loud batch items never mask quieter ones.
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

from .metrics import ACTIVE_MS_THRESHOLD, MDX2021_EPS, mdx2021_sdr


class SixStemLoss(nn.Module):
    """Weighted MDX-2021 SDR loss + `auraloss==0.4.0` default Multi-Resolution STFT loss."""

    def __init__(
        self,
        sdr_weight: float = 0.1,
        mstft_weight: float = 1.0,
        mix_consistency_weight: float = 0.0,
        stem_weights: Tuple[float, ...] = (1.0, 1.0, 1.0, 1.4, 1.4, 1.0),
        active_ms_threshold: float = ACTIVE_MS_THRESHOLD,
        silence_ref: float = 1e-4,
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
        # Mean-square power threshold (default 1e-6 -> RMS = 1e-3 = -60 dBFS),
        # invariant to chunk length and well above -90 dBFS 16-bit FLAC dither.
        self.active_ms_threshold = float(active_ms_threshold)
        self.silence_ref = float(silence_ref)
        self.eps = float(eps)

        # Official auraloss 0.4.0 default MultiResolutionSTFTLoss (Parallel WaveGAN, ICASSP 2020)
        self.mstft = _AuralossMRSTFT()
        self.register_buffer("stem_weights", torch.tensor(stem_weights, dtype=torch.float32), persistent=False)

    def _sdr_loss(self, pred: torch.Tensor, target: torch.Tensor, is_active: torch.Tensor) -> torch.Tensor:
        """Weighted negative MDX-2021 SDR on active stems + bounded silence penalty on inactive stems."""
        safe_ref = torch.where(is_active[:, :, None, None], target, torch.ones_like(target))
        active_neg_sdr = -mdx2021_sdr(pred, safe_ref, eps=self.eps)  # [B, K]

        err_ms = (target - pred).pow(2).mean(dim=(-2, -1))  # [B, K]
        silent_loss = 10.0 * torch.log10(1.0 + err_ms / self.silence_ref)

        per_stem_loss = torch.where(is_active, active_neg_sdr, silent_loss)  # [B, K]
        w = self.stem_weights.view(1, -1)
        return (per_stem_loss * w).sum(dim=1).mean() / w.sum()

    def _mstft_loss(self, pred: torch.Tensor, target: torch.Tensor, is_active: torch.Tensor) -> torch.Tensor:
        """Per-sample weighted `auraloss` default M-STFT loss across active `(b, k)` stems."""
        total_loss = pred.new_tensor(0.0)
        total_weight = pred.new_tensor(0.0)

        bsz, n_stems = pred.shape[0], pred.shape[1]
        for b in range(bsz):
            for k in range(n_stems):
                if not bool(is_active[b, k]):
                    continue
                stem_loss = self.mstft(pred[b : b + 1, k], target[b : b + 1, k])
                wk = self.stem_weights[k]
                total_loss = total_loss + wk * stem_loss
                total_weight = total_weight + wk

        if float(total_weight.item()) <= 0.0:
            return pred.new_tensor(0.0)
        return total_loss / total_weight

    def _mix_loss(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        """Soft mixture reconstruction loss: auraloss M-STFT + 10x waveform L1 on sum(stems)."""
        mix_pred = pred.sum(dim=1)  # [B, C, L]
        mix_true = target.sum(dim=1)  # [B, C, L]
        wave_l1 = F.l1_loss(mix_pred, mix_true)

        mix_ms = mix_true.pow(2).mean(dim=(-2, -1))  # [B]
        stft_total = pred.new_tensor(0.0)
        n_active = 0
        for b in range(mix_pred.shape[0]):
            if float(mix_ms[b].item()) <= self.active_ms_threshold:
                continue
            stft_total = stft_total + self.mstft(mix_pred[b : b + 1], mix_true[b : b + 1])
            n_active += 1
        stft_term = stft_total / float(n_active) if n_active > 0 else pred.new_tensor(0.0)
        return stft_term + 10.0 * wave_l1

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

            ref_ms = target.pow(2).mean(dim=(-2, -1))  # [B, K]
            is_active = ref_ms > self.active_ms_threshold

            sdr_loss = self._sdr_loss(pred, target, is_active)
            mstft_loss = self._mstft_loss(pred, target, is_active)

            if self.mix_consistency_weight > 0.0:
                mix_loss = self._mix_loss(pred, target)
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
