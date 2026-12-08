"""Core neural network building blocks for AsymmetricSCNet6.

Includes:
  - RMSNorm, SwiGLU, and 1D rotary embedding helpers
  - Sequence mixers: RoPESelfAttentionBlock, BiMamba3Block (official Triton
    kernel or exact PyTorch Mamba3Reference fallback), and BiLSTMBlock
  - AsymmetricDualPathBlock (alternating Spectral and Temporal axis mixers)
  - Harmonic-preserving 3-band sparse encoder/decoder blocks (Conv2dResBlock,
    SparseDownStage, SparseUpStage)
"""

from __future__ import annotations

import math
from typing import List, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

from .constants import AxisMixerType

try:
    from mamba_ssm.modules.mamba3 import Mamba3 as _OfficialMamba3

    HAS_MAMBA3_KERNEL = True
except ImportError:
    _OfficialMamba3 = None
    HAS_MAMBA3_KERNEL = False


# ---------------------------------------------------------------------------
# Normalization & Feed-Forward Primitives
# ---------------------------------------------------------------------------


class RMSNorm(nn.Module):
    """FP32-stabilized Root Mean Square Layer Normalization (safe under BF16)."""

    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        norm_x = x.float()
        rms = torch.rsqrt(norm_x.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return (norm_x * rms).to(x.dtype) * self.weight


class SwiGLU(nn.Module):
    """SwiGLU feed-forward network."""

    def __init__(self, dim: int, hidden_dim: int, dropout: float = 0.0) -> None:
        super().__init__()
        self.w_gate_up = nn.Linear(dim, 2 * hidden_dim, bias=False)
        self.w_down = nn.Linear(hidden_dim, dim, bias=False)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        gate, up = self.w_gate_up(x).chunk(2, dim=-1)
        return self.w_down(self.drop(F.silu(gate) * up))


def _rotate_half(x: torch.Tensor) -> torch.Tensor:
    """Rotate even/odd feature pairs for 2D rotary embeddings: [..., 2d] -> [..., 2d]."""
    x1 = x[..., ::2]
    x2 = x[..., 1::2]
    return torch.stack((-x2, x1), dim=-1).flatten(-2)


def _apply_rotary(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """Apply precomputed cos/sin (shape [..., d]) to rotary pairs in `x` [..., 2d]."""
    cos_2 = torch.repeat_interleave(cos, 2, dim=-1).to(x.dtype)
    sin_2 = torch.repeat_interleave(sin, 2, dim=-1).to(x.dtype)
    return (x * cos_2) + (_rotate_half(x) * sin_2)


# ---------------------------------------------------------------------------
# Sequence Mixers: RoPE Attention, Mamba-3 (Official + Exact Ref), BiLSTM
# ---------------------------------------------------------------------------


class RoPESelfAttentionBlock(nn.Module):
    """Pre-RMSNorm Multi-Head Self-Attention with 1D RoPE + SwiGLU FFN."""

    def __init__(
        self,
        dim: int,
        num_heads: int = 6,
        ffn_mult: float = 3.5,
        rope_base: float = 10000.0,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        if dim % num_heads != 0:
            raise ValueError(f"dim ({dim}) must be divisible by num_heads ({num_heads})")
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        if self.head_dim % 2 != 0:
            raise ValueError(f"head_dim ({self.head_dim}) must be even for RoPE")

        inv_freq = 1.0 / (
            rope_base ** (torch.arange(0, self.head_dim, 2, dtype=torch.float32) / self.head_dim)
        )
        self.register_buffer("inv_freq", inv_freq, persistent=False)

        self.norm1 = RMSNorm(dim)
        self.qkv = nn.Linear(dim, 3 * dim, bias=False)
        self.proj = nn.Linear(dim, dim, bias=False)
        self.attn_drop = dropout

        ffn_hidden = int((dim * ffn_mult * 2) / 3)
        ffn_hidden = ((ffn_hidden + 7) // 8) * 8  # Tensor-Core alignment
        self.norm2 = RMSNorm(dim)
        self.ffn = SwiGLU(dim, ffn_hidden, dropout=dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: [N, L, C] -> [N, L, C]."""
        n_batch, seq_len, dim = x.shape

        h = self.norm1(x)
        qkv = self.qkv(h).view(n_batch, seq_len, 3, self.num_heads, self.head_dim)
        q, k, v = qkv.unbind(dim=2)  # each [N, L, H, D]
        q = q.transpose(1, 2)  # [N, H, L, D]
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)

        pos = torch.arange(seq_len, device=x.device, dtype=torch.float32)
        angles = torch.outer(pos, self.inv_freq)  # [L, D/2]
        cos = angles.cos()[None, None, :, :]  # [1, 1, L, D/2]
        sin = angles.sin()[None, None, :, :]
        q = _apply_rotary(q, cos, sin)
        k = _apply_rotary(k, cos, sin)

        attn_out = F.scaled_dot_product_attention(
            q, k, v, dropout_p=self.attn_drop if self.training else 0.0
        )
        attn_out = attn_out.transpose(1, 2).contiguous().view(n_batch, seq_len, dim)
        x = x + self.proj(attn_out)
        x = x + self.ffn(self.norm2(x))
        return x


class Mamba3Reference(nn.Module):
    """Pure-PyTorch reference of unidirectional Mamba-3 (SISO).

    Implements the core Mamba-3 recurrence when `mamba_ssm` is not installed:
      1. Data-dependent complex rotary state transition (RoPE applied to B, C).
      2. 2nd-order exponential-trapezoidal discretization via learned `trap` gate:
         h_t = alpha_t * h_{t-1}
               + dt_t * [(1 - lambda_t) * alpha_t * (B_{t-1} (x) x_{t-1})
                         + lambda_t * (B_t (x) x_t)]
    """

    def __init__(
        self,
        d_model: int,
        d_state: int = 64,
        expand: int = 1,
        headdim: int = 64,
        rope_fraction: float = 0.5,
    ) -> None:
        super().__init__()
        self.d_model = d_model
        self.d_state = d_state
        self.d_inner = expand * d_model
        if self.d_inner % headdim != 0:
            raise ValueError(f"d_inner ({self.d_inner}) must be divisible by headdim ({headdim})")
        self.headdim = headdim
        self.nheads = self.d_inner // headdim

        self.rotary_dim = int(d_state * rope_fraction)
        self.rotary_dim = (self.rotary_dim // 2) * 2  # Ensure even pair count
        self.num_rope_pairs = self.rotary_dim // 2

        # Single fused input projection: z, x, B, C, dt, trap_logit, theta_angle
        proj_dim = (
            2 * self.d_inner
            + 2 * self.nheads * d_state
            + 2 * self.nheads
            + self.nheads * self.num_rope_pairs
        )
        self.in_proj = nn.Linear(d_model, proj_dim, bias=False)

        self.A_log = nn.Parameter(torch.log(torch.empty(self.nheads).uniform_(1.0, 8.0)))
        self.D = nn.Parameter(torch.ones(self.nheads))
        self.dt_bias = nn.Parameter(torch.empty(self.nheads).uniform_(-4.0, -2.0))
        self.A_log._no_weight_decay = True  # type: ignore[attr-defined]
        self.D._no_weight_decay = True  # type: ignore[attr-defined]
        self.dt_bias._no_weight_decay = True  # type: ignore[attr-defined]

        self.out_norm = RMSNorm(self.d_inner)
        self.out_proj = nn.Linear(self.d_inner, d_model, bias=False)

    def forward(self, u: torch.Tensor) -> torch.Tensor:
        """u: [N, L, d_model] -> [N, L, d_model]."""
        batch, seq_len, _ = u.shape
        orig_dtype = u.dtype

        splits = [
            self.d_inner,
            self.d_inner,
            self.nheads * self.d_state,
            self.nheads * self.d_state,
            self.nheads,
            self.nheads,
            self.nheads * self.num_rope_pairs,
        ]
        z, x, b_raw, c_raw, dt_raw, trap_raw, theta_raw = self.in_proj(u).split(splits, dim=-1)

        x_h = x.view(batch, seq_len, self.nheads, self.headdim).float()
        b_h = b_raw.view(batch, seq_len, self.nheads, self.d_state).float()
        c_h = c_raw.view(batch, seq_len, self.nheads, self.d_state).float()

        dt = F.softplus(dt_raw.float() + self.dt_bias.float()).clamp(1e-4, 1.0)  # [N, L, H]
        lam = torch.sigmoid(trap_raw.float())  # Trapezoidal interpolation gate in (0, 1)
        alpha = torch.exp(-dt * torch.exp(self.A_log.float()))  # State decay in (0, 1)

        # Complex-valued state space via cumulative data-dependent rotary angles on B & C
        if self.rotary_dim > 0:
            theta = theta_raw.view(batch, seq_len, self.nheads, self.num_rope_pairs).float()
            cum_phase = torch.cumsum(dt.unsqueeze(-1) * theta, dim=1)
            cos, sin = cum_phase.cos(), cum_phase.sin()
            b_rot = _apply_rotary(b_h[..., : self.rotary_dim], cos, sin)
            c_rot = _apply_rotary(c_h[..., : self.rotary_dim], cos, sin)
            b_h = torch.cat([b_rot, b_h[..., self.rotary_dim :]], dim=-1)
            c_h = torch.cat([c_rot, c_h[..., self.rotary_dim :]], dim=-1)

        # 2nd-order exponential-trapezoidal scan across L
        state = x_h.new_zeros(batch, self.nheads, self.d_state, self.headdim)
        prev_bx = x_h.new_zeros(batch, self.nheads, self.d_state, self.headdim)
        outputs: List[torch.Tensor] = []

        for t in range(seq_len):
            cur_bx = b_h[:, t].unsqueeze(-1) * x_h[:, t].unsqueeze(-2)  # [N, H, S, P]
            a_t = alpha[:, t, :, None, None]
            dt_t = dt[:, t, :, None, None]
            lam_t = lam[:, t, :, None, None]

            if t == 0:
                state = dt_t * cur_bx
            else:
                state = a_t * state + dt_t * ((1.0 - lam_t) * a_t * prev_bx + lam_t * cur_bx)
            prev_bx = cur_bx

            y_t = torch.einsum("nhsp,nhs->nhp", state, c_h[:, t])
            y_t = y_t + self.D.float()[None, :, None] * x_h[:, t]
            outputs.append(y_t)

        y = torch.stack(outputs, dim=1).reshape(batch, seq_len, self.d_inner).to(orig_dtype)
        y = self.out_norm(y) * F.silu(z)
        return self.out_proj(y)


class BiMamba3Block(nn.Module):
    """Mask-safe Bidirectional Mamba-3 sequence mixer.

    Uses official `mamba_ssm.modules.mamba3.Mamba3` (Triton kernel) when available,
    otherwise falls back seamlessly to `Mamba3Reference`.
    """

    def __init__(
        self,
        dim: int,
        d_state: int = 64,
        expand: int = 1,
        headdim: int = 64,
        chunk_size: int = 64,
        is_mimo: bool = False,
        mimo_rank: int = 4,
        grad_checkpoint: bool | None = None,
    ) -> None:
        super().__init__()
        self.chunk_size = chunk_size
        self.grad_checkpoint = (not HAS_MAMBA3_KERNEL) if grad_checkpoint is None else bool(grad_checkpoint)
        self.norm = RMSNorm(dim)

        def _make_direction() -> nn.Module:
            if HAS_MAMBA3_KERNEL and _OfficialMamba3 is not None:
                return _OfficialMamba3(
                    d_model=dim,
                    d_state=d_state,
                    expand=expand,
                    headdim=headdim,
                    ngroups=1,
                    rope_fraction=0.5,
                    is_mimo=is_mimo,
                    mimo_rank=mimo_rank,
                    chunk_size=chunk_size,
                )
            return Mamba3Reference(
                d_model=dim,
                d_state=d_state,
                expand=expand,
                headdim=headdim,
                rope_fraction=0.5,
            )

        self.fwd_mamba = _make_direction()
        self.bwd_mamba = _make_direction()
        self.merge = nn.Linear(dim, dim, bias=False)
        # Small residual initialization stabilizes deep hybrid Attention-SSM stacks
        nn.init.normal_(self.merge.weight, mean=0.0, std=0.02 / math.sqrt(2.0))

    def _run_causal(self, mixer: nn.Module, seq: torch.Tensor) -> torch.Tensor:
        """Right-pad sequence to `chunk_size` multiple, run causal SSM, and slice back."""
        orig_dtype = seq.dtype
        seq_len = seq.shape[1]
        pad_len = (-seq_len) % self.chunk_size
        if pad_len > 0 and HAS_MAMBA3_KERNEL:
            seq = F.pad(seq, (0, 0, 0, pad_len))

        # Ensure uniform autocast dtype & contiguity for official Mamba-3 Triton backward tl.dot()
        if HAS_MAMBA3_KERNEL and seq.is_cuda and torch.is_autocast_enabled():
            seq_in = seq.to(torch.get_autocast_gpu_dtype()).contiguous()
        else:
            seq_in = seq.contiguous()

        if self.grad_checkpoint and self.training and torch.is_grad_enabled():
            out = checkpoint(mixer, seq_in, use_reentrant=False)
        else:
            out = mixer(seq_in)
        return out[:, :seq_len, :].to(orig_dtype)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: [N, L, C] -> [N, L, C]."""
        h = self.norm(x)
        y_fwd = self._run_causal(self.fwd_mamba, h)
        # Flip BEFORE padding so trailing pad zeros never pollute the reverse initial state
        h_rev = torch.flip(h, dims=[1])
        y_bwd = torch.flip(self._run_causal(self.bwd_mamba, h_rev), dims=[1])
        return x + self.merge(y_fwd + y_bwd)


class BiLSTMBlock(nn.Module):
    """Symmetric-RNN ablation baseline block (iso-parameter matched at 0.75 * dim)."""

    def __init__(self, dim: int, hidden_dim: int | None = None) -> None:
        super().__init__()
        hidden = hidden_dim or max(16, int(round(dim * 0.75)))
        self.norm = RMSNorm(dim)
        self.lstm = nn.LSTM(
            input_size=dim,
            hidden_size=hidden,
            num_layers=1,
            batch_first=True,
            bidirectional=True,
        )
        self.proj = nn.Linear(2 * hidden, dim, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.norm(x)
        out, _ = self.lstm(h)
        return x + self.proj(out)


def build_axis_mixer(
    mixer_type: AxisMixerType,
    dim: int,
    num_heads: int = 6,
    d_state: int = 64,
    mamba_expand: int = 1,
    headdim: int = 64,
    dropout: float = 0.0,
    grad_checkpoint: bool | None = None,
) -> nn.Module:
    """Factory supporting proposed Asymmetric model and all 2x2 ablation baselines."""
    if mixer_type == "rope_attn":
        return RoPESelfAttentionBlock(dim=dim, num_heads=num_heads, dropout=dropout)
    if mixer_type == "mamba3":
        return BiMamba3Block(
            dim=dim,
            d_state=d_state,
            expand=mamba_expand,
            headdim=headdim,
            grad_checkpoint=grad_checkpoint,
        )
    if mixer_type == "bilstm":
        return BiLSTMBlock(dim=dim)
    raise ValueError(f"Unsupported axis mixer type: {mixer_type!r}")


# ---------------------------------------------------------------------------
# Asymmetric Spectral-Temporal Block
# ---------------------------------------------------------------------------


class AsymmetricDualPathBlock(nn.Module):
    """Alternates Spectral-axis modeling (along F') and Temporal-axis modeling (along T)."""

    def __init__(
        self,
        dim: int,
        spectral_type: AxisMixerType = "rope_attn",
        temporal_type: AxisMixerType = "mamba3",
        num_heads: int = 6,
        d_state: int = 64,
        mamba_expand: int = 1,
        headdim: int = 64,
        dropout: float = 0.0,
        grad_checkpoint: bool | None = None,
    ) -> None:
        super().__init__()
        self.spectral_mixer = build_axis_mixer(
            spectral_type, dim, num_heads, d_state, mamba_expand, headdim, dropout, grad_checkpoint
        )
        self.temporal_mixer = build_axis_mixer(
            temporal_type, dim, num_heads, d_state, mamba_expand, headdim, dropout, grad_checkpoint
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: [B, F, T, C] -> [B, F, T, C]."""
        b, f_bins, t_frames, c = x.shape

        # 1. Spectral axis: fold (B, T) into batch, attend/scan across F
        x_spec = x.permute(0, 2, 1, 3).reshape(b * t_frames, f_bins, c)
        x_spec = self.spectral_mixer(x_spec)
        x = x_spec.reshape(b, t_frames, f_bins, c).permute(0, 2, 1, 3).contiguous()

        # 2. Temporal axis: fold (B, F) into batch, scan across T
        x_temp = x.reshape(b * f_bins, t_frames, c)
        x_temp = self.temporal_mixer(x_temp)
        return x_temp.reshape(b, f_bins, t_frames, c)


# ---------------------------------------------------------------------------
# Harmonic-Preserving 3-Band Sparse Encoder & Sub-Pixel Decoder
# ---------------------------------------------------------------------------


class Conv2dResBlock(nn.Module):
    """Lightweight depthwise-separable 2D TF residual block with GroupNorm."""

    def __init__(self, channels: int, groups: int = 8) -> None:
        super().__init__()
        num_groups = math.gcd(channels, groups)
        self.dw = nn.Conv2d(channels, channels, kernel_size=3, padding=1, groups=channels, bias=False)
        self.norm1 = nn.GroupNorm(num_groups, channels)
        self.pw1 = nn.Conv2d(channels, channels * 2, kernel_size=1, bias=False)
        self.pw2 = nn.Conv2d(channels * 2, channels, kernel_size=1, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = F.gelu(self.norm1(self.dw(x)))
        h = self.pw2(F.gelu(self.pw1(h)))
        return x + h


class SparseDownStage(nn.Module):
    """Compresses 3 frequency subbands with band-specific integer frequency strides."""

    def __init__(self, c_in: int, c_out: int, strides: Tuple[int, int, int]) -> None:
        super().__init__()
        self.downs = nn.ModuleList()
        self.blocks = nn.ModuleList()
        num_groups = math.gcd(c_out, 8)

        for s_f in strides:
            if s_f == 1:
                conv = nn.Conv2d(c_in, c_out, kernel_size=(3, 3), stride=(1, 1), padding=(1, 1), bias=False)
            else:
                conv = nn.Conv2d(c_in, c_out, kernel_size=(s_f, 3), stride=(s_f, 1), padding=(0, 1), bias=False)
            self.downs.append(nn.Sequential(conv, nn.GroupNorm(num_groups, c_out), nn.GELU()))
            self.blocks.append(Conv2dResBlock(c_out))

    def forward(self, bands: Tuple[torch.Tensor, ...]) -> Tuple[torch.Tensor, ...]:
        return tuple(
            block(down(b)) for b, down, block in zip(bands, self.downs, self.blocks)
        )


class SparseUpStage(nn.Module):
    """Fuses U-Net skip connections and upsamples each subband via 1D Sub-Pixel shuffle."""

    def __init__(self, c_in: int, c_out: int, strides: Tuple[int, int, int]) -> None:
        super().__init__()
        self.strides = strides
        self.skip_fusions = nn.ModuleList()
        self.blocks = nn.ModuleList()
        self.ups = nn.ModuleList()
        num_groups = math.gcd(c_in, 8)

        for s_f in strides:
            self.skip_fusions.append(
                nn.Sequential(
                    nn.Conv2d(2 * c_in, c_in, kernel_size=1, bias=False),
                    nn.GroupNorm(num_groups, c_in),
                    nn.GELU(),
                )
            )
            self.blocks.append(Conv2dResBlock(c_in))
            self.ups.append(nn.Conv2d(c_in, c_out * s_f, kernel_size=1, bias=False))

    def forward(
        self,
        bands: Tuple[torch.Tensor, ...],
        skips: Tuple[torch.Tensor, ...],
    ) -> Tuple[torch.Tensor, ...]:
        out_bands: List[torch.Tensor] = []
        for x, skip, s_f, fuse, block, up in zip(
            bands, skips, self.strides, self.skip_fusions, self.blocks, self.ups
        ):
            h = block(fuse(torch.cat([x, skip], dim=1)))
            h = up(h)  # [B, c_out * s_f, F_b, T]
            if s_f > 1:
                bsz, _, f_bins, t_frames = h.shape
                c_out = h.shape[1] // s_f
                h = h.view(bsz, c_out, s_f, f_bins, t_frames).permute(0, 1, 3, 2, 4).contiguous()
                h = h.view(bsz, c_out, f_bins * s_f, t_frames)
            out_bands.append(h)
        return tuple(out_bands)
