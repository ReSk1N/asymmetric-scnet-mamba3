"""Loss functions for 6-stem music source separation."""

from __future__ import annotations

from typing import Dict, Sequence, Tuple, Union

import torch
import torch.nn as nn
import torch.nn.functional as F


class SixStemLoss(nn.Module):
    """Numerically stable 6-stem loss (handles silent piano/guitar targets without NaN).

    Combines:
      1. Stem-weighted waveform L1 loss (higher weight on guitar & piano by default)
      2. Multi-resolution amplitude-compressed complex STFT L1 loss
      3. Mixture consistency L1 loss (`sum(pred_stems) ~= sum(target_stems)`)
    """

    def __init__(
        self,
        fft_sizes: Sequence[int] = (1024, 2048, 4096),
        compress_exp: float = 0.3,
        stft_weight: float = 1.0,
        mix_consistency_weight: float = 0.2,
        stem_weights: Tuple[float, ...] = (1.0, 1.0, 1.0, 1.4, 1.4, 1.0),
    ) -> None:
        super().__init__()
        self.fft_sizes = tuple(fft_sizes)
        self.compress_exp = compress_exp
        self.stft_weight = stft_weight
        self.mix_consistency_weight = mix_consistency_weight
        self.register_buffer("stem_weights", torch.tensor(stem_weights, dtype=torch.float32), persistent=False)
        for n_fft in self.fft_sizes:
            self.register_buffer(f"win_{n_fft}", torch.hann_window(n_fft), persistent=False)

    def _compressed_stft_l1(self, pred: torch.Tensor, target: torch.Tensor, n_fft: int) -> torch.Tensor:
        """Amplitude-compressed complex STFT L1 loss on flattened [N, L] signals."""
        hop = n_fft // 4
        win: torch.Tensor = getattr(self, f"win_{n_fft}").float()
        p_spec = torch.stft(pred, n_fft, hop, n_fft, win, center=True, normalized=True, return_complex=True)
        t_spec = torch.stft(target, n_fft, hop, n_fft, win, center=True, normalized=True, return_complex=True)

        p_mag = (p_spec.abs() + 1e-7).pow(self.compress_exp)
        t_mag = (t_spec.abs() + 1e-7).pow(self.compress_exp)

        # Phase-preserving compressed complex representation: |S|^c * (S / |S|)
        p_comp = p_spec * (p_mag / (p_spec.abs() + 1e-7))
        t_comp = t_spec * (t_mag / (t_spec.abs() + 1e-7))
        return F.l1_loss(p_mag, t_mag) + F.l1_loss(torch.view_as_real(p_comp), torch.view_as_real(t_comp))

    def forward(
        self,
        pred_stems: torch.Tensor,
        target_stems: torch.Tensor,
        return_components: bool = False,
    ) -> Union[torch.Tensor, Tuple[torch.Tensor, Dict[str, float]]]:
        """Compute weighted 6-stem loss. Both inputs have shape `[B, 6, 2, L]`."""
        with torch.amp.autocast(device_type=pred_stems.device.type, enabled=False):
            pred = pred_stems.float()
            target = target_stems.float()
            bsz, k_stems, ch, length = pred.shape

            w = self.stem_weights.view(1, k_stems, 1, 1)
            wave_loss = (w * (pred - target).abs()).mean()

            stft_loss = pred.new_tensor(0.0)
            p_flat = pred.reshape(bsz * k_stems * ch, length)
            t_flat = target.reshape(bsz * k_stems * ch, length)
            for n_fft in self.fft_sizes:
                stft_loss = stft_loss + self._compressed_stft_l1(p_flat, t_flat, n_fft)
            stft_loss = stft_loss / len(self.fft_sizes)

            mix_pred = pred.sum(dim=1)
            mix_true = target.sum(dim=1)
            mix_loss = F.l1_loss(mix_pred, mix_true)

            total = wave_loss + self.stft_weight * stft_loss + self.mix_consistency_weight * mix_loss

        if return_components:
            return total, {
                "loss": float(total.detach().item()),
                "wave_loss": float(wave_loss.detach().item()),
                "stft_loss": float(stft_loss.detach().item()),
                "mix_loss": float(mix_loss.detach().item()),
            }
        return total
