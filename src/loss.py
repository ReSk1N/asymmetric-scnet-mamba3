"""Loss functions for 6-stem music source separation.

Combines:
  1. Exact MDX 2021 SDR loss on audible stems (`RMS > -60 dBFS`) + bounded
     silence penalty on inactive/bleed stems (`RMS <= -60 dBFS`).
  2. Official `auraloss==0.4.0` default `MultiResolutionSTFTLoss` (Parallel
     WaveGAN, ICASSP 2020), aggregated with per-stem macro-averaging so rare
     stems (`other`, `piano`) are never diluted by common stems (`V/D/B`).
  3. Optional `v3` weak-stem & M-STFT upgrades inspired by `bs-roformer-sw_v2`:
     - Additive smooth dB `sdr_guard`: `ReLU(sdr_margin_db - SDR)` focuses extra
       gradient onto stems currently below `sdr_margin_db` (e.g., 6.0 dB) without
       removing base `-SDR` gradient from strong stems.
     - `_stem_excess`: penalizes mean + worst-stem (`amax`) M-STFT above target
       `stem_mstft_target` (default `1.25`).
     - `complex_loss`: normalized stereo complex STFT L1 across `(512, 1024, 2048)`
       with `1e-12`-safe smooth modulus for stereo phase preservation.
     - `low_energy_over`: penalizes `ReLU(log|est| - log|ref|)` in quiet TF bins
       (`|ref| <= 1e-4`), suppressing log-magnitude bleed.
     - Soft mixture consistency (`mix_consistency_weight`): `auraloss` M-STFT +
       `10x` waveform L1 on `sum(pred_stems)` vs `mixture`.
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

from .metrics import (
    ACCEPTANCE_FFT_SIZES,
    ACCEPTANCE_HOP_SIZES,
    ACTIVE_MS_THRESHOLD,
    MDX2021_EPS,
    acceptance_mstft_parts,
    mdx2021_sdr,
)


class SixStemLoss(nn.Module):
    """Macro-balanced MDX-2021 SDR + `auraloss==0.4.0` M-STFT + weak-stem auxiliary terms."""

    def __init__(
        self,
        sdr_weight: float = 0.1,
        mstft_weight: float = 1.0,
        acc_mstft_weight: float = 0.0,
        acc_log_weight: float = 1.0,
        mix_consistency_weight: float = 0.0,
        sdr_guard_weight: float = 0.0,
        sdr_margin_db: float = 6.0,
        complex_weight: float = 0.0,
        low_energy_over_weight: float = 0.0,
        low_energy_threshold: float = 1e-4,
        stem_excess_mean_weight: float = 0.0,
        stem_excess_max_weight: float = 0.0,
        stem_mstft_target: float = 1.25,
        stem_weights: Tuple[float, ...] = (1.0, 1.0, 1.0, 1.4, 1.4, 1.0),
        active_ms_threshold: float = ACTIVE_MS_THRESHOLD,
        silence_ref: float = 1e-4,
        eps: float = MDX2021_EPS,
    ) -> None:
        super().__init__()
        if mstft_weight > 0.0 and _AuralossMRSTFT is None:
            raise ImportError(
                "auraloss==0.4.0 is required when mstft_weight > 0. "
                "Install it with: pip install auraloss==0.4.0"
            ) from _AURALOSS_IMPORT_ERROR

        self.sdr_weight = float(sdr_weight)
        self.mstft_weight = float(mstft_weight)
        self.acc_mstft_weight = float(acc_mstft_weight)
        self.acc_log_weight = float(acc_log_weight)
        self.mix_consistency_weight = float(mix_consistency_weight)
        self.sdr_guard_weight = float(sdr_guard_weight)
        self.sdr_margin_db = float(sdr_margin_db)
        self.complex_weight = float(complex_weight)
        self.low_energy_over_weight = float(low_energy_over_weight)
        self.low_energy_threshold = float(low_energy_threshold)
        self.stem_excess_mean_weight = float(stem_excess_mean_weight)
        self.stem_excess_max_weight = float(stem_excess_max_weight)
        self.stem_mstft_target = float(stem_mstft_target)
        self.active_ms_threshold = float(active_ms_threshold)
        self.silence_ref = float(silence_ref)
        self.eps = float(eps)

        # Official auraloss 0.4.0 default MultiResolutionSTFTLoss (Parallel WaveGAN, ICASSP 2020)
        self.mstft = _AuralossMRSTFT() if _AuralossMRSTFT is not None else None
        self.register_buffer("stem_weights", torch.tensor(stem_weights, dtype=torch.float32), persistent=False)
        for size in ACCEPTANCE_FFT_SIZES:
            self.register_buffer(f"aux_win_{size}", torch.hann_window(size), persistent=False)

    def _macro_mean(
        self,
        values: torch.Tensor,
        mask: torch.Tensor,
        use_stem_weights: bool = True,
    ) -> torch.Tensor:
        """Average within each stem first, then across represented stems in the batch."""
        counts = mask.sum(dim=0)  # [K]
        present = counts > 0
        if not bool(present.any()):
            return values.sum() * 0.0
        per_stem = (values * mask.float()).sum(dim=0) / counts.clamp_min(1).float()  # [K]
        if use_stem_weights:
            w = self.stem_weights[present]
            return (per_stem[present] * w).sum() / w.sum()
        return per_stem[present].mean()

    def _sdr_and_guard(
        self,
        pred: torch.Tensor,
        target: torch.Tensor,
        is_active: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Return (weighted base SDR/silence loss, macro-averaged weak-stem dB hinge guard)."""
        safe_ref = torch.where(is_active[:, :, None, None], target, torch.ones_like(target))
        active_sdr = mdx2021_sdr(pred, safe_ref, eps=self.eps)  # [B, K]
        active_neg_sdr = -active_sdr

        err_ms = (target - pred).pow(2).mean(dim=(-2, -1))  # [B, K]
        silent_loss = 10.0 * torch.log10(1.0 + err_ms / self.silence_ref)

        per_stem_loss = torch.where(is_active, active_neg_sdr, silent_loss)  # [B, K]
        w = self.stem_weights.view(1, -1)
        base_sdr_loss = (per_stem_loss * w).sum(dim=1).mean() / w.sum()

        if self.sdr_guard_weight > 0.0:
            guard_grid = F.relu(self.sdr_margin_db - active_sdr)  # [B, K], 0 when SDR >= margin
            sdr_guard = self._macro_mean(guard_grid, is_active, use_stem_weights=False)
        else:
            sdr_guard = pred.new_tensor(0.0)

        return base_sdr_loss, sdr_guard

    def _mstft_and_excess(
        self,
        pred: torch.Tensor,
        target: torch.Tensor,
        is_active: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Compute (auraloss_mstft, acceptance_mstft, excess_mean, excess_max) on active stems."""
        bsz, n_stems = pred.shape[0], pred.shape[1]
        zero = pred.sum() * 0.0
        if not bool(is_active.any()):
            return zero, zero, zero, zero

        need_excess = self.stem_excess_mean_weight > 0.0 or self.stem_excess_max_weight > 0.0
        mstft_loss = zero
        mstft_grid: torch.Tensor | None = None

        if self.mstft_weight > 0.0 or (need_excess and self.acc_mstft_weight <= 0.0):
            assert self.mstft is not None
            active_vals = [
                self.mstft(pred[b : b + 1, k], target[b : b + 1, k])
                for b in range(bsz)
                for k in range(n_stems)
                if bool(is_active[b, k])
            ]
            mstft_grid = pred.new_zeros((bsz, n_stems)).masked_scatter(
                is_active, torch.stack(active_vals)
            )
            mstft_loss = self._macro_mean(mstft_grid, is_active, use_stem_weights=True)

        acc_mstft_loss = zero
        acc_grid: torch.Tensor | None = None
        if self.acc_mstft_weight > 0.0:
            parts = acceptance_mstft_parts(target[is_active], pred[is_active])
            acc_weighted = parts["spectral_convergence"] + self.acc_log_weight * parts["log_magnitude"]
            acc_grid = pred.new_zeros((bsz, n_stems)).masked_scatter(is_active, acc_weighted)
            acc_mstft_loss = self._macro_mean(acc_grid, is_active, use_stem_weights=True)
            # Track true unweighted acceptance M-STFT (`sc + logmag`) for the exact <1.3 excess bar
            acc_raw_grid = pred.new_zeros((bsz, n_stems)).masked_scatter(is_active, parts["mstft"])
        else:
            acc_raw_grid = None

        if need_excess:
            excess_source = acc_raw_grid if acc_raw_grid is not None else mstft_grid
            assert excess_source is not None
            counts = is_active.sum(dim=0)
            present = counts > 0
            per_stem = (excess_source * is_active.float()).sum(dim=0) / counts.clamp_min(1).float()
            excess = F.relu(per_stem[present] / self.stem_mstft_target - 1.0)
            excess_mean = excess.mean()
            excess_max = excess.amax()
        else:
            excess_mean, excess_max = zero, zero

        return mstft_loss, acc_mstft_loss, excess_mean, excess_max

    def _complex_and_low_energy(
        self,
        pred: torch.Tensor,
        target: torch.Tensor,
        is_active: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Stereo normalized complex STFT L1 + quiet-bin log over-prediction penalty."""
        zero = pred.sum() * 0.0
        need_complex = self.complex_weight > 0.0
        need_low = self.low_energy_over_weight > 0.0
        if (not need_complex and not need_low) or (not bool(is_active.any())):
            return zero, zero

        sel_pred = pred[is_active]  # [M, 2, L]
        sel_ref = target[is_active]  # [M, 2, L]
        n_sel = sel_pred.shape[0]

        complex_loss = zero
        if need_complex:
            p_flat = sel_pred.reshape(n_sel * 2, -1)
            r_flat = sel_ref.reshape(n_sel * 2, -1)
            per_res = []
            for size, hop in zip(ACCEPTANCE_FFT_SIZES, ACCEPTANCE_HOP_SIZES):
                win: torch.Tensor = getattr(self, f"aux_win_{size}").float()
                r_c = torch.stft(r_flat, size, hop, size, win, center=True, normalized=False, return_complex=True)
                e_c = torch.stft(p_flat, size, hop, size, win, center=True, normalized=False, return_complex=True)
                r_c = r_c.reshape(n_sel, 2, *r_c.shape[-2:])
                e_c = e_c.reshape(n_sel, 2, *e_c.shape[-2:])
                # Smooth 1e-12-safe modulus avoids 0/0 NaN gradients at exact matches
                err = torch.sqrt((e_c.real - r_c.real).square() + (e_c.imag - r_c.imag).square() + 1e-12)
                ref_mag = torch.sqrt(r_c.real.square() + r_c.imag.square() + 1e-12)
                per_res.append(err.mean(dim=(-3, -2, -1)) / ref_mag.mean(dim=(-3, -2, -1)).clamp_min(1e-8))
            grid = pred.new_zeros(is_active.shape).masked_scatter(is_active, torch.stack(per_res, dim=0).mean(dim=0))
            complex_loss = self._macro_mean(grid, is_active, use_stem_weights=False)

        low_energy_over = zero
        if need_low:
            ref_mid = sel_ref.mean(dim=-2)  # [M, L]
            pred_mid = sel_pred.mean(dim=-2)
            per_res = []
            for size, hop in zip(ACCEPTANCE_FFT_SIZES, ACCEPTANCE_HOP_SIZES):
                win = getattr(self, f"aux_win_{size}").float()
                r_c = torch.stft(ref_mid, size, hop, size, win, center=True, normalized=False, return_complex=True)
                e_c = torch.stft(pred_mid, size, hop, size, win, center=True, normalized=False, return_complex=True)
                r_mag = torch.sqrt(r_c.real.square() + r_c.imag.square() + 1e-16).clamp_min(1e-8)
                e_mag = torch.sqrt(e_c.real.square() + e_c.imag.square() + 1e-16).clamp_min(1e-8)
                quiet_bins = (r_mag <= self.low_energy_threshold).float()
                per_res.append((F.relu(e_mag.log() - r_mag.log()) * quiet_bins).mean(dim=(-2, -1)))
            grid = pred.new_zeros(is_active.shape).masked_scatter(is_active, torch.stack(per_res, dim=0).mean(dim=0))
            low_energy_over = self._macro_mean(grid, is_active, use_stem_weights=False)

        return complex_loss, low_energy_over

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
            if self.mstft is not None:
                stft_total = stft_total + self.mstft(mix_pred[b : b + 1], mix_true[b : b + 1])
            else:
                stft_total = stft_total + acceptance_mstft_parts(mix_true[b : b + 1], mix_pred[b : b + 1])["mstft"].mean()
            n_active += 1
        stft_term = stft_total / float(n_active) if n_active > 0 else pred.new_tensor(0.0)
        return stft_term + 10.0 * wave_l1

    def forward(
        self,
        pred_stems: torch.Tensor,
        target_stems: torch.Tensor,
        return_components: bool = False,
    ) -> Union[torch.Tensor, Tuple[torch.Tensor, Dict[str, float]]]:
        """Compute full weighted 6-stem loss on `[B, 6, 2, L]`."""
        with torch.amp.autocast(device_type=pred_stems.device.type, enabled=False):
            pred = pred_stems.float()
            target = target_stems.float()

            ref_ms = target.pow(2).mean(dim=(-2, -1))  # [B, K]
            is_active = ref_ms > self.active_ms_threshold

            sdr_loss, sdr_guard = self._sdr_and_guard(pred, target, is_active)
            mstft_loss, acc_mstft_loss, excess_mean, excess_max = self._mstft_and_excess(pred, target, is_active)
            complex_loss, low_energy_over = self._complex_and_low_energy(pred, target, is_active)

            if self.mix_consistency_weight > 0.0:
                mix_loss = self._mix_loss(pred, target)
            else:
                mix_loss = pred.new_tensor(0.0)

            total = (
                self.sdr_weight * sdr_loss
                + self.mstft_weight * mstft_loss
                + self.acc_mstft_weight * acc_mstft_loss
                + self.mix_consistency_weight * mix_loss
                + self.sdr_guard_weight * sdr_guard
                + self.complex_weight * complex_loss
                + self.low_energy_over_weight * low_energy_over
                + self.stem_excess_mean_weight * excess_mean
                + self.stem_excess_max_weight * excess_max
            )

        if return_components:
            return total, {
                "loss": float(total.detach().item()),
                "sdr_loss": float(sdr_loss.detach().item()),
                "mstft_loss": float(mstft_loss.detach().item()),
                "acc_mstft_loss": float(acc_mstft_loss.detach().item()),
                "mix_loss": float(mix_loss.detach().item()),
                "sdr_guard": float(sdr_guard.detach().item()),
                "complex_loss": float(complex_loss.detach().item()),
                "low_energy_over": float(low_energy_over.detach().item()),
                "excess_mean": float(excess_mean.detach().item()),
                "excess_max": float(excess_max.detach().item()),
            }
        return total
