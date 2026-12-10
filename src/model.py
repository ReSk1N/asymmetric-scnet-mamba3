"""Full 6-stem AsymmetricSCNet6 model and preset builder."""

from __future__ import annotations

import math
from typing import Any, Dict, List, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from .constants import AxisMixerType, STEM_NAMES
from .layers import AsymmetricDualPathBlock, SparseDownStage, SparseUpStage


class AsymmetricSCNet6(nn.Module):
    """6-Stem Asymmetric Spectral-Temporal Sparse Compression Network.

    Subband frequency layout at 44.1 kHz (`n_fft=4096`, `F=2048` active bins):
      - Low  (0 - 2.76 kHz):     256 bins  -> strides (1, 2, 4) -> 32 bottleneck bins (8x)
      - Mid  (2.76 - 11.02 kHz): 768 bins  -> strides (2, 2, 8) -> 24 bottleneck bins (32x)
      - High (11.02 - 22.05 kHz):1024 bins -> strides (4, 4, 8) ->  8 bottleneck bins (128x)
      Total bottleneck frequency length: F' = 32 + 24 + 8 = 64 bins.
    """

    BAND_BINS: Tuple[int, int, int] = (256, 768, 1024)
    STAGE_STRIDES: Tuple[Tuple[int, int, int], ...] = (
        (1, 2, 4),
        (2, 2, 4),
        (4, 8, 8),
    )

    def __init__(
        self,
        num_stems: int = len(STEM_NAMES),
        audio_channels: int = 2,
        n_fft: int = 4096,
        hop_length: int = 1024,
        win_length: int = 4096,
        dims: Tuple[int, int, int] = (64, 128, 192),
        num_layers: int = 6,
        spectral_type: AxisMixerType = "rope_attn",
        temporal_type: AxisMixerType = "mamba3",
        num_heads: int = 6,
        d_state: int = 64,
        mamba_expand: int = 1,
        headdim: int = 64,
        dropout: float = 0.0,
        normalize_input: bool = True,
        use_complex_mask: bool = False,
        grad_checkpoint: bool | None = None,
    ) -> None:
        super().__init__()
        if n_fft // 2 != sum(self.BAND_BINS):
            raise ValueError(f"n_fft // 2 ({n_fft // 2}) must equal sum(BAND_BINS) ({sum(self.BAND_BINS)})")

        self.num_stems = num_stems
        self.audio_channels = audio_channels
        self.n_fft = n_fft
        self.hop_length = hop_length
        self.win_length = win_length
        self.normalize_input = normalize_input
        self.use_complex_mask = bool(use_complex_mask)

        bottleneck_bins = list(self.BAND_BINS)
        for s0, s1, s2 in self.STAGE_STRIDES:
            bottleneck_bins = [
                bottleneck_bins[0] // s0,
                bottleneck_bins[1] // s1,
                bottleneck_bins[2] // s2,
            ]
        self.bottleneck_bins: Tuple[int, int, int] = (
            bottleneck_bins[0],
            bottleneck_bins[1],
            bottleneck_bins[2],
        )

        self.register_buffer("window", torch.hann_window(win_length), persistent=False)

        in_spec_ch = audio_channels * 2  # Complex (real, imag) per audio channel = 4
        c1, c2, c3 = dims

        self.enc_stages = nn.ModuleList(
            [
                SparseDownStage(in_spec_ch, c1, self.STAGE_STRIDES[0]),
                SparseDownStage(c1, c2, self.STAGE_STRIDES[1]),
                SparseDownStage(c2, c3, self.STAGE_STRIDES[2]),
            ]
        )

        self.trunk = nn.ModuleList(
            [
                AsymmetricDualPathBlock(
                    dim=c3,
                    spectral_type=spectral_type,
                    temporal_type=temporal_type,
                    num_heads=num_heads,
                    d_state=d_state,
                    mamba_expand=mamba_expand,
                    headdim=headdim,
                    dropout=dropout,
                    grad_checkpoint=grad_checkpoint,
                )
                for _ in range(num_layers)
            ]
        )

        self.dec_stages = nn.ModuleList(
            [
                SparseUpStage(c3, c2, self.STAGE_STRIDES[2]),
                SparseUpStage(c2, c1, self.STAGE_STRIDES[1]),
                SparseUpStage(c1, c1, self.STAGE_STRIDES[0]),
            ]
        )

        if self.use_complex_mask:
            # Gated complex ratio mask head: outputs (m_re, m_im, gate_logit) per stem & stereo channel
            mask_out_ch = num_stems * audio_channels * 3
            self.out_head = nn.Sequential(
                nn.GroupNorm(math.gcd(c1, 8), c1),
                nn.GELU(),
                nn.Conv2d(c1, c1 * 2, kernel_size=1, bias=False),
                nn.GroupNorm(math.gcd(c1 * 2, 8), c1 * 2),
                nn.GELU(),
                nn.Conv2d(c1 * 2, mask_out_ch, kernel_size=1),
            )
            # Initialize mask head near identity-safe mid-gate so early gradients are smooth
            final_conv = self.out_head[-1]
            assert isinstance(final_conv, nn.Conv2d) and final_conv.bias is not None
            nn.init.zeros_(final_conv.bias)
            with torch.no_grad():
                bias_view = final_conv.bias.view(num_stems, audio_channels, 3)
                bias_view[:, :, 0] = 0.15  # m_re ~ 0.30
                bias_view[:, :, 1] = 0.0   # m_im ~ 0.0
                bias_view[:, :, 2] = 0.0   # sigmoid(0) = 0.5
        else:
            self.out_head = nn.Sequential(
                nn.GroupNorm(math.gcd(c1, 8), c1),
                nn.GELU(),
                nn.Conv2d(c1, num_stems * in_spec_ch, kernel_size=1),
            )

    def _stft(self, wav: torch.Tensor) -> Tuple[torch.Tensor, int]:
        """Waveform [B, C_a, L] -> Real/Imag spectrogram [B, 2*C_a, 2048, T] (FP32-safe)."""
        bsz, ch, orig_len = wav.shape
        padded_len = max(orig_len, self.n_fft)
        rem = (padded_len - self.n_fft) % self.hop_length
        if rem != 0:
            padded_len += self.hop_length - rem
        if padded_len > orig_len:
            wav = F.pad(wav, (0, padded_len - orig_len))

        flat = wav.reshape(bsz * ch, padded_len)
        with torch.amp.autocast(device_type=wav.device.type, enabled=False):
            spec = torch.stft(
                flat.float(),
                n_fft=self.n_fft,
                hop_length=self.hop_length,
                win_length=self.win_length,
                window=self.window.float(),
                center=True,
                normalized=True,
                return_complex=True,
            )  # [B*C_a, 2049, T]
            spec_ri = torch.view_as_real(spec)  # [B*C_a, 2049, T, 2]

        f_full, t_frames, _ = spec_ri.shape[1:]
        spec_ri = (
            spec_ri.view(bsz, ch, f_full, t_frames, 2)
            .permute(0, 1, 4, 2, 3)
            .reshape(bsz, ch * 2, f_full, t_frames)
        )
        # Drop single Nyquist bin (2049 -> 2048) for exact integer subband compression
        return spec_ri[:, :, :-1, :].to(wav.dtype), padded_len

    def _istft(self, spec_out: torch.Tensor, padded_len: int, orig_len: int) -> torch.Tensor:
        """Real/Imag [B, K * 2 * C_a, 2048, T] -> Waveforms [B, K, C_a, orig_len] (FP32)."""
        bsz, _, f_bins, t_frames = spec_out.shape
        spec = spec_out.view(bsz, self.num_stems, self.audio_channels, 2, f_bins, t_frames)
        # Restore zero Nyquist bin (2048 -> 2049)
        spec = F.pad(spec, (0, 0, 0, 1))
        spec = spec.permute(0, 1, 2, 4, 5, 3).contiguous()  # [B, K, C_a, 2049, T, 2]

        with torch.amp.autocast(device_type=spec_out.device.type, enabled=False):
            spec_complex = torch.view_as_complex(spec.float())
            flat = spec_complex.reshape(bsz * self.num_stems * self.audio_channels, f_bins + 1, t_frames)
            wav = torch.istft(
                flat,
                n_fft=self.n_fft,
                hop_length=self.hop_length,
                win_length=self.win_length,
                window=self.window.float(),
                center=True,
                normalized=True,
                length=padded_len,
            )
        wav = wav.view(bsz, self.num_stems, self.audio_channels, padded_len)
        return wav[..., :orig_len]

    def forward(self, mixture: torch.Tensor) -> torch.Tensor:
        """Separate stereo mixture `[B, 2, L]` -> `[B, 6, 2, L]` in `STEM_NAMES` order."""
        if mixture.ndim != 3 or mixture.shape[1] != self.audio_channels:
            raise ValueError(
                f"Expected mixture shape [B, {self.audio_channels}, L], got {tuple(mixture.shape)}"
            )
        orig_len = mixture.shape[-1]

        if self.normalize_input:
            gain = mixture.float().pow(2).mean(dim=(1, 2), keepdim=True).clamp(min=1e-8).sqrt()
            mixture_norm = mixture / gain.to(mixture.dtype)
        else:
            gain = None
            mixture_norm = mixture

        spec_in, padded_len = self._stft(mixture_norm)  # [B, 4, 2048, T]
        bands: Tuple[torch.Tensor, ...] = tuple(torch.split(spec_in, self.BAND_BINS, dim=2))

        skips: List[Tuple[torch.Tensor, ...]] = []
        for enc in self.enc_stages:
            bands = enc(bands)
            skips.append(bands)

        # Bottleneck: [B, C3, F'=64, T] -> [B, 64, T, C3]
        z = torch.cat(bands, dim=2).permute(0, 2, 3, 1).contiguous()
        for block in self.trunk:
            z = block(z)
        z = z.permute(0, 3, 1, 2).contiguous()

        bands = tuple(torch.split(z, self.bottleneck_bins, dim=2))
        for dec, skip in zip(self.dec_stages, reversed(skips)):
            bands = dec(bands, skip)

        full_feat = torch.cat(bands, dim=2)  # [B, C1, 2048, T]
        raw_out = self.out_head(full_feat)
        if self.use_complex_mask:
            bsz, _, f_bins, t_frames = raw_out.shape
            with torch.amp.autocast(device_type=raw_out.device.type, enabled=False):
                # raw_out: [B, K, C_a, 3, F, T] -> bounded CRM ([-2, 2]) + sigmoid silence gate
                m = raw_out.float().view(bsz, self.num_stems, self.audio_channels, 3, f_bins, t_frames)
                m_re = 2.0 * torch.tanh(m[:, :, :, 0])
                m_im = 2.0 * torch.tanh(m[:, :, :, 1])
                gate = torch.sigmoid(m[:, :, :, 2])

                # spec_in: [B, 2*C_a, F, T] -> [B, 1, C_a, 2, F, T]
                x_ri = spec_in.float().view(bsz, 1, self.audio_channels, 2, f_bins, t_frames)
                x_re = x_ri[:, :, :, 0]
                x_im = x_ri[:, :, :, 1]

                y_re = gate * (m_re * x_re - m_im * x_im)
                y_im = gate * (m_re * x_im + m_im * x_re)
                spec_est = torch.stack((y_re, y_im), dim=3).reshape(
                    bsz, self.num_stems * self.audio_channels * 2, f_bins, t_frames
                )
        else:
            spec_est = raw_out  # [B, 24, 2048, T]
        stems = self._istft(spec_est, padded_len=padded_len, orig_len=orig_len)  # [B, 6, 2, L]

        if gain is not None:
            stems = stems * gain.unsqueeze(1)
        return stems

    def configure_param_groups(self, weight_decay: float = 1e-2) -> List[Dict[str, object]]:
        """Separate decay vs. no-decay parameters (critical for Mamba-3 + Attention stability)."""
        decay, no_decay = [], []
        for name, param in self.named_parameters():
            if not param.requires_grad:
                continue
            if (
                param.ndim <= 1
                or name.endswith(".bias")
                or name.endswith("_bias")
                or "norm" in name.lower()
                or any(k in name for k in ("A_log", "dt_bias", "B_bias", "C_bias", ".D"))
                or getattr(param, "_no_weight_decay", False)
            ):
                no_decay.append(param)
            else:
                decay.append(param)
        return [
            {"params": decay, "weight_decay": weight_decay},
            {"params": no_decay, "weight_decay": 0.0},
        ]


MODEL_PRESETS: Dict[str, Dict[str, Any]] = {
    "large": {
        "dims": (64, 128, 256),
        "num_layers": 8,
        "num_heads": 8,
        "d_state": 64,
        "headdim": 64,
    },
    "default": {
        "dims": (64, 128, 192),
        "num_layers": 6,
        "num_heads": 6,
        "d_state": 64,
        "headdim": 64,
    },
    "small": {
        "dims": (48, 96, 128),
        "num_layers": 4,
        "num_heads": 4,
        "d_state": 64,
        "headdim": 64,
    },
    "tiny": {
        "dims": (32, 64, 96),
        "num_layers": 2,
        "num_heads": 4,
        "d_state": 32,
        "headdim": 32,
    },
}


def build_model(preset: str = "default", **overrides: Any) -> AsymmetricSCNet6:
    """Instantiate `AsymmetricSCNet6` from a named preset with optional overrides."""
    if preset not in MODEL_PRESETS:
        raise ValueError(f"Unknown model preset {preset!r}. Choose from {sorted(MODEL_PRESETS)}")
    cfg = dict(MODEL_PRESETS[preset])
    cfg.update({k: v for k, v in overrides.items() if v is not None})
    return AsymmetricSCNet6(**cfg)
