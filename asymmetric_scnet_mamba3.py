"""Backward-compatible entry point re-exporting modular components from `src/`."""

from __future__ import annotations

import torch

from src.constants import AxisMixerType, STEM_NAMES
from src.layers import (
    HAS_MAMBA3_KERNEL,
    AsymmetricDualPathBlock,
    BiLSTMBlock,
    BiMamba3Block,
    Conv2dResBlock,
    Mamba3Reference,
    RMSNorm,
    RoPESelfAttentionBlock,
    SparseDownStage,
    SparseUpStage,
    SwiGLU,
    build_axis_mixer,
)
from src.loss import SixStemLoss
from src.model import AsymmetricSCNet6, build_model

__all__ = [
    "AxisMixerType",
    "AsymmetricDualPathBlock",
    "AsymmetricSCNet6",
    "BiLSTMBlock",
    "BiMamba3Block",
    "Conv2dResBlock",
    "HAS_MAMBA3_KERNEL",
    "Mamba3Reference",
    "RMSNorm",
    "RoPESelfAttentionBlock",
    "STEM_NAMES",
    "SixStemLoss",
    "SparseDownStage",
    "SparseUpStage",
    "SwiGLU",
    "build_axis_mixer",
    "build_model",
]


if __name__ == "__main__":
    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.bfloat16 if (device == "cuda" and torch.cuda.is_bf16_supported()) else torch.float32

    model = AsymmetricSCNet6(
        dims=(64, 128, 192),
        num_layers=6,
        spectral_type="rope_attn",
        temporal_type="mamba3",
    ).to(device)

    n_params = sum(p.numel() for p in model.parameters()) / 1e6
    print(f"Model: AsymmetricSCNet6 | Kernel backend: {'mamba_ssm Triton' if HAS_MAMBA3_KERNEL else 'PyTorch Ref'}")
    print(f"Total parameters: {n_params:.2f}M | Device: {device} | AMP dtype: {dtype}")

    dummy_mix = torch.randn(2, 2, 44100 * 2, device=device)
    with torch.amp.autocast(device_type=device, dtype=dtype, enabled=(dtype != torch.float32)):
        est_stems = model(dummy_mix)

    criterion = SixStemLoss().to(device)
    dummy_targets = torch.randn_like(est_stems)
    loss = criterion(est_stems, dummy_targets)
    loss.backward()

    print(f"Input shape : {tuple(dummy_mix.shape)}")
    print(f"Output shape: {tuple(est_stems.shape)}  -> stems: {STEM_NAMES}")
    print(f"Loss        : {loss.item():.4f} (backward pass OK)")
