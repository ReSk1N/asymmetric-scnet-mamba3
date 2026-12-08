"""Loss functions for 6-stem music source separation: SDR + Multi-Resolution STFT (M-STFT)."""

from __future__ import annotations

from typing import Dict, Sequence, Tuple, Union

import torch
import torch.nn as nn
import torch.nn.functional as F


class SixStemLoss(nn.Module):
    """Combined silent-stem-safe SDR loss + Multi-Resolution STFT (M-STFT) loss.

    Components:
      1. **SDR Loss (`sdr_loss`)**:
         - On active stems (target energy > `silence_threshold`): negative
           stabilized SDR in dB, `-10 * log10((||s||^2 + eps) / (||s - s_hat||^2 + eps))`,
           capped at `sdr_max_db` for gradient stability.
         - On silent stems (e.g., missing guitar/piano): smooth silence energy
           penalty `10 * log10(1 + ||s_hat||^2 / silence_ref)` so zero targets
           never produce NaN or exploding gradients.
      2. **Multi-Resolution STFT Loss (`mstft_loss`)**:
         Across multiple FFT windows (default 512, 1024, 2048, 4096 at 44.1 kHz):
         - Amplitude-compressed magnitude L1 (`|S|^c`)
         - Phase-preserving compressed complex L1 (`|S|^c * S / |S|`)
         - Stabilized spectral convergence (`|| |S| - |S_hat| ||_F / (|| |S| ||_F + eps)`)
      3. **Optional Mixture Consistency (`mix_loss`)**:
         L1 penalty between `sum(pred_stems)` and `sum(target_stems)`.
    """

    def __init__(
        self,
        fft_sizes: Sequence[int] = (512, 1024, 2048, 4096),
        compress_exp: float = 0.3,
        sdr_weight: float = 0.1,
        mstft_weight: float = 1.0,
        sc_weight: float = 0.5,
        mix_consistency_weight: float = 0.1,
        stem_weights: Tuple[float, ...] = (1.0, 1.0, 1.0, 1.4, 1.4, 1.0),
        silence_threshold: float = 1e-6,
        silence_ref: float = 1e-3,
        sdr_max_db: float = 30.0,
        eps: float = 1e-7,
    ) -> None:
        super().__init__()
        self.fft_sizes = tuple(fft_sizes)
        self.compress_exp = compress_exp
        self.sdr_weight = sdr_weight
        self.mstft_weight = mstft_weight
        self.sc_weight = sc_weight
        self.mix_consistency_weight = mix_consistency_weight
        self.silence_threshold = silence_threshold
        self.silence_ref = silence_ref
        self.sdr_max_db = sdr_max_db
        self.eps = eps

        self.register_buffer("stem_weights", torch.tensor(stem_weights, dtype=torch.float32), persistent=False)
        for n_fft in self.fft_sizes:
            self.register_buffer(f"win_{n_fft}", torch.hann_window(n_fft), persistent=False)

    def _sdr_loss(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        """Silent-stem-safe weighted negative SDR loss in dB for `[B, K, C, L]`."""
        # Mean-square energies per (batch, stem) over channels & time
        sig_power = target.pow(2).mean(dim=(2, 3))  # [B, K]
        err_power = (target - pred).pow(2).mean(dim=(2, 3))  # [B, K]
        pred_power = pred.pow(2).mean(dim=(2, 3))  # [B, K]

        # Active stems: -SDR (capped at sdr_max_db via soft floor on error power)
        min_err = sig_power * (10.0 ** (-self.sdr_max_db / 10.0))
        active_sdr = 10.0 * torch.log10((sig_power + self.eps) / (err_power + min_err + self.eps))
        active_loss = -active_sdr

        # Silent stems: smooth dB penalty pushing predicted energy toward 0
        silent_loss = 10.0 * torch.log10(1.0 + pred_power / self.silence_ref)

        is_active = sig_power > self.silence_threshold
        per_stem_loss = torch.where(is_active, active_loss, silent_loss)  # [B, K]

        w = self.stem_weights.view(1, -1)
        return (per_stem_loss * w).sum(dim=1).mean() / w.sum()

    def _mstft_single(
        self,
        pred: torch.Tensor,
        target: torch.Tensor,
        n_fft: int,
        weights_flat: torch.Tensor,
        active_flat: torch.Tensor,
    ) -> torch.Tensor:
        """Single-resolution STFT loss (compressed mag + complex L1 + active-only SC)."""
        hop = n_fft // 4
        win: torch.Tensor = getattr(self, f"win_{n_fft}").float()
        p_spec = torch.stft(pred, n_fft, hop, n_fft, win, center=True, normalized=True, return_complex=True)
        t_spec = torch.stft(target, n_fft, hop, n_fft, win, center=True, normalized=True, return_complex=True)

        p_abs = p_spec.abs()
        t_abs = t_spec.abs()

        p_mag = (p_abs + self.eps).pow(self.compress_exp)
        t_mag = (t_abs + self.eps).pow(self.compress_exp)

        # Phase-preserving compressed complex representation: |S|^c * (S / |S|)
        p_comp = p_spec * (p_mag / (p_abs + self.eps))
        t_comp = t_spec * (t_mag / (t_abs + self.eps))

        w = weights_flat.view(-1, 1, 1)
        mag_l1 = (w * (p_mag - t_mag).abs()).mean()
        comp_l1 = (w.unsqueeze(-1) * (torch.view_as_real(p_comp) - torch.view_as_real(t_comp)).abs()).mean()

        # Spectral convergence on active stems only (silent stems are penalized by mag/comp L1 & SDR silence term)
        diff_norm = (t_abs - p_abs).pow(2).sum(dim=(1, 2)).add(self.eps).sqrt()
        targ_norm = t_abs.pow(2).sum(dim=(1, 2)).add(self.eps).sqrt()
        active_mask = active_flat.float()
        sc_per_item = torch.where(
            active_flat,
            diff_norm / (targ_norm + self.eps),
            torch.zeros_like(diff_norm),
        )
        active_weight_sum = (weights_flat * active_mask).sum().clamp(min=self.eps)
        sc = (weights_flat * sc_per_item).sum() / active_weight_sum

        return mag_l1 + comp_l1 + self.sc_weight * sc

    def forward(
        self,
        pred_stems: torch.Tensor,
        target_stems: torch.Tensor,
        return_components: bool = False,
    ) -> Union[torch.Tensor, Tuple[torch.Tensor, Dict[str, float]]]:
        """Compute weighted SDR + M-STFT loss. Both inputs have shape `[B, 6, 2, L]`."""
        with torch.amp.autocast(device_type=pred_stems.device.type, enabled=False):
            pred = pred_stems.float()
            target = target_stems.float()
            bsz, k_stems, ch, length = pred.shape

            sdr_loss = self._sdr_loss(pred, target)

            # Expand stem weights and active-stem mask to flattened [B * K * C]
            w_norm = self.stem_weights / self.stem_weights.mean()
            weights_flat = w_norm.view(1, k_stems, 1).expand(bsz, k_stems, ch).reshape(-1)
            active_flat = (
                target.pow(2).mean(dim=(2, 3), keepdim=False).gt(self.silence_threshold)
                .unsqueeze(-1)
                .expand(bsz, k_stems, ch)
                .reshape(-1)
            )
            p_flat = pred.reshape(bsz * k_stems * ch, length)
            t_flat = target.reshape(bsz * k_stems * ch, length)

            mstft_loss = pred.new_tensor(0.0)
            for n_fft in self.fft_sizes:
                mstft_loss = mstft_loss + self._mstft_single(p_flat, t_flat, n_fft, weights_flat, active_flat)
            mstft_loss = mstft_loss / len(self.fft_sizes)

            mix_pred = pred.sum(dim=1)
            mix_true = target.sum(dim=1)
            mix_loss = F.l1_loss(mix_pred, mix_true)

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
