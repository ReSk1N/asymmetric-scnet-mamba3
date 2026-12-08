"""Exponential Moving Average (EMA) of model parameters for source separation."""

from __future__ import annotations

import copy
from typing import Any, Dict

import torch
import torch.nn as nn


class ModelEMA:
    """Maintains an exponential moving average copy of a model's parameters.

    Uses a step-dependent warmup `decay_t = min(decay, (1 + step) / (10 + step))`
    so early random-initialization weights are quickly forgotten before settling
    at the target `decay` (default `0.999`).
    """

    def __init__(self, model: nn.Module, decay: float = 0.999) -> None:
        if not (0.0 < decay < 1.0):
            raise ValueError(f"EMA decay must be in (0, 1), got {decay}")
        self.decay = float(decay)
        self.num_updates = 0
        self.ema_model = copy.deepcopy(model).eval()
        for p in self.ema_model.parameters():
            p.requires_grad_(False)

    @torch.no_grad()
    def update(self, model: nn.Module) -> None:
        self.num_updates += 1
        d = min(self.decay, (1.0 + self.num_updates) / (10.0 + self.num_updates))
        one_minus_d = 1.0 - d

        ema_params = dict(self.ema_model.named_parameters())
        for name, param in model.named_parameters():
            if name in ema_params:
                ema_p = ema_params[name]
                ema_p.mul_(d).add_(param.detach().to(ema_p.dtype), alpha=one_minus_d)

        ema_buffers = dict(self.ema_model.named_buffers())
        for name, buf in model.named_buffers():
            if name in ema_buffers:
                ema_buffers[name].copy_(buf.detach())

    def state_dict(self) -> Dict[str, Any]:
        return {
            "decay": self.decay,
            "num_updates": self.num_updates,
            "model": self.ema_model.state_dict(),
        }

    def load_state_dict(self, state: Dict[str, Any]) -> None:
        self.decay = float(state.get("decay", self.decay))
        self.num_updates = int(state.get("num_updates", 0))
        self.ema_model.load_state_dict(state["model"])
