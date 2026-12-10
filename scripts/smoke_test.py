"""End-to-end smoke test for AsymmetricSCNet6 on GPU or CPU.

Checks:
  1. Device, AMP support, and Mamba-3 kernel backend (`mamba_ssm` vs PyTorch ref)
  2. Forward pass shape `[B, 6, 2, L]`
  3. Loss computation with a deliberately silent piano/guitar stem (NaN check)
  4. Backward pass + AdamW step with `configure_param_groups()`
  5. Checkpoint save/reload roundtrip and peak GPU memory report
"""

from __future__ import annotations

import argparse
import sys
import tempfile
import time
from pathlib import Path

import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.constants import SAMPLE_RATE, STEM_NAMES
from src.ema import ModelEMA
from src.layers import HAS_MAMBA3_KERNEL
from src.loss import SixStemLoss
from src.metrics import (
    acceptance_mstft_parts,
    acceptance_report,
    acceptance_selection_key,
    compute_sdr_per_stem,
)
from src.model import build_model


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Smoke-test AsymmetricSCNet6 forward/backward/checkpoint.")
    p.add_argument("--preset", type=str, default="default", choices=["large", "default", "small", "tiny"])
    p.add_argument("--batch-size", type=int, default=2)
    p.add_argument("--seconds", type=float, default=2.0)
    p.add_argument("--spectral-type", type=str, default="rope_attn", choices=["rope_attn", "mamba3", "bilstm"])
    p.add_argument("--temporal-type", type=str, default="mamba3", choices=["rope_attn", "mamba3", "bilstm"])
    p.add_argument("--amp", type=str, default="auto", choices=["auto", "bf16", "fp16", "none"])
    p.add_argument("--complex-mask", action="store_true", help="Enable gated complex ratio mask output head.")
    p.add_argument("--grad-checkpoint", action="store_true", help="Enable activation checkpointing in BiMamba3Block.")
    p.add_argument("--v3-loss", action="store_true", help="Enable v3 auxiliary loss terms to verify finite gradients.")
    p.add_argument("--v4-loss", action="store_true", help="Enable full v4 acceptance-M-STFT + weak-stem loss terms.")
    return p.parse_args()


def resolve_amp(amp_arg: str, device: torch.device) -> tuple[bool, torch.dtype]:
    if device.type != "cuda" or amp_arg == "none":
        return False, torch.float32
    if amp_arg == "bf16":
        return True, torch.bfloat16
    if amp_arg == "fp16":
        return True, torch.float16
    if torch.cuda.get_device_capability(device)[0] >= 8 and torch.cuda.is_bf16_supported():
        return True, torch.bfloat16
    return True, torch.float16


def main() -> None:
    args = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp, amp_dtype = resolve_amp(args.amp, device)

    print("=== Environment ===")
    print(f"PyTorch       : {torch.__version__}")
    print(f"Device        : {device}" + (f" ({torch.cuda.get_device_name(0)})" if device.type == "cuda" else ""))
    print(f"AMP           : {amp_dtype if use_amp else 'disabled (fp32)'}")
    print(f"Mamba-3 Kernel: {'mamba_ssm Triton' if HAS_MAMBA3_KERNEL else 'Pure-PyTorch Reference'}")

    model = build_model(
        preset=args.preset,
        spectral_type=args.spectral_type,
        temporal_type=args.temporal_type,
        use_complex_mask=args.complex_mask,
        grad_checkpoint=(True if args.grad_checkpoint else None),
    ).to(device)
    n_params = sum(p.numel() for p in model.parameters()) / 1e6
    print(
        f"Model Preset  : {args.preset} ({args.spectral_type} x {args.temporal_type}, "
        f"mask={'gated_crm' if args.complex_mask else 'direct_spec'}) | {n_params:.2f}M params"
    )

    if args.v4_loss:
        criterion = SixStemLoss(
            sdr_weight=0.1,
            mstft_weight=0.3,
            acc_mstft_weight=1.0,
            acc_log_weight=1.0,
            mix_consistency_weight=0.2,
            sdr_guard_weight=0.2,
            sdr_margin_db=6.5,
            complex_weight=0.1,
            low_energy_over_weight=0.5,
            stem_excess_mean_weight=0.3,
            stem_excess_max_weight=0.3,
            stem_mstft_target=1.20,
            stem_weights=(1.0, 1.0, 1.0, 1.5, 1.5, 2.0),
        ).to(device)
    elif args.v3_loss:
        criterion = SixStemLoss(
            mix_consistency_weight=0.2,
            sdr_guard_weight=0.15,
            sdr_margin_db=6.0,
            complex_weight=0.1,
            low_energy_over_weight=0.15,
            stem_excess_mean_weight=0.2,
            stem_excess_max_weight=0.2,
            stem_mstft_target=1.25,
        ).to(device)
    else:
        criterion = SixStemLoss().to(device)
    ema = ModelEMA(model, decay=0.999)
    optimizer = torch.optim.AdamW(model.configure_param_groups(weight_decay=1e-2), lr=3e-4)
    scaler = torch.amp.GradScaler("cuda", enabled=(use_amp and amp_dtype == torch.float16))

    length = int(round(args.seconds * SAMPLE_RATE))
    targets = torch.randn(args.batch_size, len(STEM_NAMES), 2, length, device=device) * 0.1
    # Zero out guitar & piano on sample 0 to verify silent-stem NaN safety
    targets[0, 3].zero_()
    targets[0, 4].zero_()
    mixture = targets.sum(dim=1)

    def _one_step() -> tuple[torch.Tensor, torch.Tensor, dict[str, float], torch.Tensor, float]:
        if device.type == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        optimizer.zero_grad(set_to_none=True)
        with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
            p_out = model(mixture)
            l_val, l_parts = criterion(p_out, targets, return_components=True)
        scaler.scale(l_val).backward()
        scaler.unscale_(optimizer)
        gnorm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(optimizer)
        scaler.update()
        ema.update(model)
        if device.type == "cuda":
            torch.cuda.synchronize()
        return p_out, l_val, l_parts, gnorm, time.perf_counter() - t0

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()

    # Step 1 (includes any Triton JIT compile overhead) + Step 2 (steady-state speed)
    _, _, _, _, warmup_elapsed = _one_step()
    pred, loss, parts, grad_norm, elapsed = _one_step()

    assert pred.shape == targets.shape, f"Unexpected shape {pred.shape}"
    assert torch.isfinite(loss), f"Non-finite loss: {loss}"
    assert torch.isfinite(grad_norm), f"Non-finite grad norm: {grad_norm}"
    for k, v in parts.items():
        assert torch.isfinite(torch.tensor(v)), f"Non-finite loss component {k}={v}"

    with torch.no_grad():
        sdrs = compute_sdr_per_stem(pred, targets)
        chunk_rms = targets.detach().float().pow(2).mean(dim=(-2, -1)).sqrt()
        mstft_vals = acceptance_mstft_parts(targets, pred)["mstft"]
        mstfts = {}
        for k, name in enumerate(STEM_NAMES):
            valid = chunk_rms[:, k] >= 1e-4
            mstfts[name] = round(float(mstft_vals[valid, k].mean().item()), 4) if bool(valid.any()) else None
        acc_rep = acceptance_report(sdrs, mstfts)
        sel_key = acceptance_selection_key(sdrs, mstfts)

    with tempfile.TemporaryDirectory() as tmpdir:
        ckpt_path = Path(tmpdir) / "smoke.pt"
        torch.save({"model": model.state_dict()}, ckpt_path)
        loaded = torch.load(ckpt_path, map_location=device, weights_only=True)
        model.load_state_dict(loaded["model"])

    print("\n=== Smoke Test Results ===")
    print(f"Input shape   : {tuple(mixture.shape)}")
    print(f"Output shape  : {tuple(pred.shape)} -> {STEM_NAMES}")
    print(
        f"Loss          : {parts['loss']:.4f} "
        f"(sdr={parts['sdr_loss']:.4f} dB, mstft={parts['mstft_loss']:.4f}, "
        f"acc={parts['acc_mstft_loss']:.4f}, mix={parts['mix_loss']:.4f}, "
        f"grd={parts['sdr_guard']:.3f}, cplx={parts['complex_loss']:.4f}, "
        f"low={parts['low_energy_over']:.4f}, exc_max={parts['excess_max']:.4f})"
    )
    print(f"Grad norm     : {float(grad_norm):.4f}")
    print(f"Step time     : {elapsed:.2f}s (step 1 warmup/JIT: {warmup_elapsed:.2f}s)")
    if device.type == "cuda":
        peak_gb = torch.cuda.max_memory_allocated() / (1024 ** 3)
        print(f"Peak VRAM     : {peak_gb:.2f} GB")
    print(f"Dummy SDRs    : { {k: (round(v, 2) if v is not None else None) for k, v in sdrs.items()} }")
    print(f"Dummy M-STFT  : {mstfts} | sel_key={sel_key} | passed={acc_rep['passed']}")
    print("Checkpoint    : save & reload OK")
    print("\nALL SMOKE CHECKS PASSED.")


if __name__ == "__main__":
    main()
