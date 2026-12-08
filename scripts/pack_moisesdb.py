"""One-time MoisesDB -> compact 6-stem FLAC/WAV packer for fast Colab training.

Why pre-pack?
  Raw MoisesDB stores ~120 GB of uncompressed multitrack WAV sub-stems across
  240 songs. Summing all sub-stems into the 6 canonical targets once and saving
  as lossless 16-bit FLAC shrinks storage ~4-6x and enables fast random-seek
  chunk reads on Colab's local `/content/` SSD.

Example usage on Colab:
    python scripts/pack_moisesdb.py \
        --moisesdb-path /content/moisesdb_raw \
        --output-dir /content/moisesdb_6stem \
        --tar-out /content/drive/MyDrive/moisesdb_6stem.tar
"""

from __future__ import annotations

import argparse
import json
import sys
import tarfile
from pathlib import Path
from typing import Dict, List

import numpy as np
import soundfile as sf

# Allow running directly as `python scripts/pack_moisesdb.py`
REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.constants import DIRECT_STEM_MAP, SAMPLE_RATE, STEM_NAMES


def _to_stereo(audio: np.ndarray) -> np.ndarray:
    x = np.asarray(audio, dtype=np.float32)
    if x.ndim == 1:
        x = x[None, :]
    elif x.ndim == 2 and x.shape[1] in (1, 2) and x.shape[0] > 2:
        x = x.T
    if x.shape[0] == 1:
        x = np.repeat(x, 2, axis=0)
    elif x.shape[0] != 2:
        raise ValueError(f"Expected mono/stereo audio, got shape {x.shape}")
    return np.ascontiguousarray(x, dtype=np.float32)


def _fit_len(audio: np.ndarray, length: int) -> np.ndarray:
    if audio.shape[-1] < length:
        return np.pad(audio, ((0, 0), (0, length - audio.shape[-1])))
    return np.ascontiguousarray(audio[:, :length])


def assign_splits(track_ids: List[str], val_ratio: float, test_ratio: float, seed: int) -> Dict[str, str]:
    """Deterministic split assignment by track ID (prevents any track/donor leakage)."""
    ids = sorted(track_ids)
    rng = np.random.default_rng(seed)
    perm = rng.permutation(len(ids))
    n_total = len(ids)
    n_test = max(1, int(round(n_total * test_ratio))) if test_ratio > 0 and n_total >= 3 else 0
    n_val = max(1, int(round(n_total * val_ratio))) if val_ratio > 0 and n_total >= 2 else 0
    n_train = max(1, n_total - n_val - n_test)

    splits: Dict[str, str] = {}
    for rank, idx in enumerate(perm):
        tid = ids[int(idx)]
        if rank < n_train:
            splits[tid] = "train"
        elif rank < n_train + n_val:
            splits[tid] = "val"
        else:
            splits[tid] = "test"
    return splits


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Pack MoisesDB into compact 6-stem FLAC/WAV tracks.")
    p.add_argument("--moisesdb-path", type=str, required=True, help="Root folder of extracted MoisesDB.")
    p.add_argument("--output-dir", type=str, required=True, help="Destination directory for packed 6-stem tracks.")
    p.add_argument("--sample-rate", type=int, default=SAMPLE_RATE)
    p.add_argument("--format", type=str, choices=["flac", "wav"], default="flac")
    p.add_argument("--subtype", type=str, default="PCM_16", help="SoundFile subtype (default: PCM_16).")
    p.add_argument("--val-ratio", type=float, default=0.1)
    p.add_argument("--test-ratio", type=float, default=0.1)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--max-tracks", type=int, default=None, help="Optional cap for quick subset packing.")
    p.add_argument("--tar-out", type=str, default=None, help="Optional .tar archive path (e.g. on Google Drive).")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    try:
        from moisesdb.dataset import MoisesDB
    except ImportError as exc:
        raise SystemExit(
            "moisesdb is not installed. Run: pip install git+https://github.com/moises-ai/moises-db.git"
        ) from exc

    db = MoisesDB(data_path=args.moisesdb_path, sample_rate=args.sample_rate)
    total = len(db) if args.max_tracks is None else min(len(db), args.max_tracks)
    track_ids = [str(db[i].id) for i in range(total)]
    split_map = assign_splits(track_ids, args.val_ratio, args.test_ratio, args.seed)

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    manifest_tracks: List[Dict] = []

    print(f"Packing {total} MoisesDB tracks -> {out_dir} ({args.format}/{args.subtype})")
    for i in range(total):
        track = db[i]
        tid = str(track.id)
        track_dir = out_dir / tid
        track_dir.mkdir(parents=True, exist_ok=True)

        grouped: Dict[str, List[np.ndarray]] = {name: [] for name in STEM_NAMES}
        for raw_name, raw_audio in track.stems.items():
            key = str(raw_name).lower().strip()
            target_stem = DIRECT_STEM_MAP.get(key, "other")
            grouped[target_stem].append(_to_stereo(raw_audio))

        all_arrays = [a for g in grouped.values() for a in g]
        if not all_arrays:
            print(f"  [skip] {tid}: no audio stems")
            continue

        length = max(a.shape[-1] for a in all_arrays)
        active_stems: Dict[str, bool] = {}

        # Peak-normalize only if any stem exceeds 1.0 to avoid PCM_16 clipping
        summed: Dict[str, np.ndarray] = {}
        peak = 1.0
        for stem in STEM_NAMES:
            acc = np.zeros((2, length), dtype=np.float32)
            for arr in grouped[stem]:
                acc += _fit_len(arr, length)
            summed[stem] = acc
            peak = max(peak, float(np.max(np.abs(acc))))
        scale = 0.99 / peak if peak > 1.0 else 1.0

        for stem in STEM_NAMES:
            arr = summed[stem] * scale
            active_stems[stem] = bool(np.max(np.abs(arr)) > 1e-5)
            sf.write(
                str(track_dir / f"{stem}.{args.format}"),
                arr.T,
                args.sample_rate,
                subtype=args.subtype,
            )

        manifest_tracks.append(
            {
                "track_id": tid,
                "split": split_map[tid],
                "num_frames": int(length),
                "sample_rate": int(args.sample_rate),
                "active_stems": active_stems,
            }
        )
        if (i + 1) % 10 == 0 or (i + 1) == total:
            print(f"  [{i + 1}/{total}] packed {tid} ({length / args.sample_rate:.1f}s, split={split_map[tid]})")

    manifest = {
        "sample_rate": int(args.sample_rate),
        "format": args.format,
        "stems": list(STEM_NAMES),
        "tracks": manifest_tracks,
    }
    manifest_path = out_dir / "manifest.json"
    with manifest_path.open("w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)
    print(f"Wrote {manifest_path} ({len(manifest_tracks)} tracks).")

    if args.tar_out:
        tar_path = Path(args.tar_out)
        tar_path.parent.mkdir(parents=True, exist_ok=True)
        print(f"Archiving {out_dir} -> {tar_path} ...")
        with tarfile.open(tar_path, "w") as tar:
            tar.add(out_dir, arcname=".")
        print(f"Done! Archive size: {tar_path.stat().st_size / (1024 ** 3):.2f} GB")


if __name__ == "__main__":
    main()
