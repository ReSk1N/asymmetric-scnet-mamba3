"""Asymmetric SCNet + Mamba-3 6-stem music source separation package."""

from .constants import AUGMENTABLE_STEMS, SAMPLE_RATE, STEM_NAMES, AxisMixerType
from .ema import ModelEMA
from .loss import SixStemLoss
from .metrics import (
    ACCEPTANCE_ACTIVE_RMS,
    ACCEPTANCE_MSTFT_MAX,
    ACCEPTANCE_SDR_MIN,
    ACTIVE_MS_THRESHOLD,
    MDX2021_EPS,
    acceptance_mstft_parts,
    acceptance_report,
    acceptance_selection_key,
    compute_sdr_per_stem,
    mdx2021_sdr,
)
from .model import AsymmetricSCNet6, build_model

__all__ = [
    "ACCEPTANCE_ACTIVE_RMS",
    "ACCEPTANCE_MSTFT_MAX",
    "ACCEPTANCE_SDR_MIN",
    "ACTIVE_MS_THRESHOLD",
    "AUGMENTABLE_STEMS",
    "AxisMixerType",
    "AsymmetricSCNet6",
    "MDX2021_EPS",
    "ModelEMA",
    "SAMPLE_RATE",
    "STEM_NAMES",
    "SixStemLoss",
    "acceptance_mstft_parts",
    "acceptance_report",
    "acceptance_selection_key",
    "build_model",
    "compute_sdr_per_stem",
    "mdx2021_sdr",
]
