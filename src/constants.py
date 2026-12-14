"""Shared constants for 6-stem music source separation."""

from __future__ import annotations

from typing import Literal, Tuple

# Canonical 6-stem ordering shared across model, loss, metrics, and datasets.
STEM_NAMES: Tuple[str, ...] = (
    "vocals",
    "drums",
    "bass",
    "guitar",
    "piano",
    "other",
)

AUGMENTABLE_STEMS: Tuple[str, ...] = ("guitar", "piano")

DIRECT_STEM_MAP = {
    "vocals": "vocals",
    "drums": "drums",
    "percussion": "drums",
    "bass": "bass",
    "guitar": "guitar",
    "piano": "piano",
}

SAMPLE_RATE: int = 44100

AxisMixerType = Literal["rope_attn", "mamba3", "bilstm"]
