"""One-time MoisesDB -> compact 6-stem FLAC/WAV packer for fast Colab training.

Supports two input modes:
  1. `--zip-path /content/moisesdb.zip` (RECOMMENDED on Colab):
     Streams tracks directly out of `moisesdb.zip` one song at a time without
     extracting the ~120 GB uncompressed raw multitracks to disk.
  2. `--moisesdb-path /content/moisesdb_raw`:
     Reads an already-extracted MoisesDB directory via `moisesdb.dataset.MoisesDB`.

Example (Colab zero-extraction streaming pack):
    python scripts/pack_moisesdb.py \
        --zip-path /content/moisesdb.zip \
        --output-dir /content/moisesdb_6stem \
        --tar-out /content/drive/MyDrive/moisesdb_6stem.tar
"""

from __future__ import annotations

import argparse
import concurrent.futures
import io
import json
import os
import sys
import tarfile
import time
import zipfile
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import librosa
import numpy as np
import soundfile as sf

# Allow running directly as `python scripts/pack_moisesdb.py`
REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.constants import DIRECT_STEM_MAP, SAMPLE_RATE, STEM_NAMES

AUDIO_EXTS = {".wav", ".flac", ".ogg", ".aif", ".aiff"}


def _to_stereo(audio: np.ndarray) -> np.ndarray:
    x = np.asarray(audio, dtype=np.float32)
    if x.ndim == 1:
        x = x[None, :]
    elif x.ndim == 2 and x.shape[1] in (1, 2) and x.shape[0] > 2:
        x = x.T
    if x.shape[0] == 1:
        x = np.repeat(x, 2, axis=0)
    elif x.shape[0] > 2:
        x = x[:2]
    return np.ascontiguousarray(x, dtype=np.float32)


def _fit_len(audio: np.ndarray, length: int) -> np.ndarray:
    if audio.shape[-1] < length:
        return np.pad(audio, ((0, 0), (0, length - audio.shape[-1])))
    return np.ascontiguousarray(audio[:, :length])


def assign_splits(
    track_ids: List[str],
    val_ratio: float,
    test_ratio: float,
    seed: int,
    artist_map: Optional[Dict[str, str]] = None,
) -> Dict[str, str]:
    """Deterministic artist-disjoint split assignment (prevents track/artist/donor leakage)."""
    ids = sorted(track_ids)
    n_total = len(ids)
    n_test = max(1, int(round(n_total * test_ratio))) if test_ratio > 0 and n_total >= 3 else 0
    n_val = max(1, int(round(n_total * val_ratio))) if val_ratio > 0 and n_total >= 2 else 0
    n_train = max(1, n_total - n_val - n_test)

    rng = np.random.default_rng(seed)
    if artist_map:
        groups: Dict[str, List[str]] = defaultdict(list)
        for tid in ids:
            artist_key = (artist_map.get(tid) or tid).strip().lower()
            groups[artist_key].append(tid)
        group_keys = sorted(groups.keys())
        perm = rng.permutation(len(group_keys))
        splits: Dict[str, str] = {}
        c_test, c_val = 0, 0
        # Fill test & val artist groups up to target track counts, remainder -> train
        for idx in perm:
            g_tracks = groups[group_keys[int(idx)]]
            if c_test < n_test and (c_test + len(g_tracks) <= n_test + 2):
                for tid in g_tracks:
                    splits[tid] = "test"
                c_test += len(g_tracks)
            elif c_val < n_val and (c_val + len(g_tracks) <= n_val + 2):
                for tid in g_tracks:
                    splits[tid] = "val"
                c_val += len(g_tracks)
            else:
                for tid in g_tracks:
                    splits[tid] = "train"
        return splits

    perm = rng.permutation(len(ids))
    splits = {}
    for rank, idx in enumerate(perm):
        tid = ids[int(idx)]
        if rank < n_train:
            splits[tid] = "train"
        elif rank < n_train + n_val:
            splits[tid] = "val"
        else:
            splits[tid] = "test"
    return splits


def _write_packed_track(
    track_dir: Path,
    grouped: Dict[str, List[np.ndarray]],
    sample_rate: int,
    fmt: str,
    subtype: str,
) -> Optional[Tuple[int, Dict[str, bool]]]:
    """Sum grouped sub-stems into 6 canonical stems and write lossless FLAC/WAV."""
    all_arrays = [a for g in grouped.values() for a in g]
    if not all_arrays:
        return None

    length = max(a.shape[-1] for a in all_arrays)
    summed: Dict[str, np.ndarray] = {}
    peak = 1.0
    for stem in STEM_NAMES:
        acc = np.zeros((2, length), dtype=np.float32)
        for arr in grouped[stem]:
            acc += _fit_len(arr, length)
        summed[stem] = acc
        if acc.size:
            peak = max(peak, float(np.max(np.abs(acc))))

    # Preserve exact stem-sum additivity while preventing PCM_16 clipping
    scale = 0.99 / peak if peak > 1.0 else 1.0
    track_dir.mkdir(parents=True, exist_ok=True)

    active_stems: Dict[str, bool] = {}
    for stem in STEM_NAMES:
        arr = summed[stem] * scale
        active_stems[stem] = bool(np.max(np.abs(arr)) > 1e-5)
        sf.write(
            str(track_dir / f"{stem}.{fmt}"),
            arr.T,
            sample_rate,
            subtype=subtype,
        )

    meta = {
        "num_frames": int(length),
        "sample_rate": int(sample_rate),
        "active_stems": active_stems,
    }
    (track_dir / ".meta.json").write_text(json.dumps(meta), encoding="utf-8")
    return length, active_stems


def _discover_zip_tracks(zf: zipfile.ZipFile) -> Tuple[Dict[str, List[Tuple[str, str]]], Dict[str, str]]:
    """Map track_id -> list of (zip_member_name, raw_stem_folder_name) and artist_map from moisesdb.zip."""
    track_prefixes: Dict[str, str] = {}
    artist_map: Dict[str, str] = {}
    all_names = zf.namelist()

    # Locate tracks via data.json markers (works for moisesdb_v0.1/<id>/data.json or nested layouts)
    for name in all_names:
        norm = name.replace("\\", "/")
        if norm.endswith("/data.json") and "__MACOSX" not in norm:
            prefix = norm[: -len("data.json")]  # e.g. "moisesdb_v0.1/<uuid>/"
            parts = [p for p in prefix.split("/") if p]
            if parts:
                tid = parts[-1]
                track_prefixes[prefix] = tid
                try:
                    info = json.loads(zf.read(name).decode("utf-8"))
                    if isinstance(info, dict) and info.get("artist"):
                        artist_map[tid] = str(info["artist"])
                except Exception:
                    pass

    if not track_prefixes:
        raise RuntimeError(
            "Could not find any '<track_id>/data.json' entries inside zip archive. "
            f"First 10 entries: {all_names[:10]}"
        )

    tracks: Dict[str, List[Tuple[str, str]]] = defaultdict(list)
    for name in all_names:
        norm = name.replace("\\", "/")
        if norm.endswith("/") or "__MACOSX" in norm:
            continue
        ext = Path(norm).suffix.lower()
        if ext not in AUDIO_EXTS:
            continue

        # Match against owning track prefix
        # Format: <prefix><stem_folder>/<filename>.wav
        parts = [p for p in norm.split("/") if p]
        if len(parts) < 3:
            continue
        stem_folder = parts[-2]
        track_id = parts[-3]
        candidate_prefix = "/".join(parts[:-2]) + "/"
        if candidate_prefix in track_prefixes:
            tracks[track_prefixes[candidate_prefix]].append((name, stem_folder))
        elif track_id in track_prefixes.values():
            tracks[track_id].append((name, stem_folder))

    return dict(sorted(tracks.items())), artist_map


def _pack_single_zip_track(
    task: Tuple[str, str, List[Tuple[str, str]], str, int, str, str, str],
) -> Optional[Dict]:
    """Worker-safe function to pack one track directly from moisesdb.zip."""
    zip_path_str, tid, members, out_dir_str, sample_rate, fmt, subtype, split = task
    track_dir = Path(out_dir_str) / tid
    meta_file = track_dir / ".meta.json"

    if meta_file.is_file() and all((track_dir / f"{s}.{fmt}").is_file() for s in STEM_NAMES):
        cached = json.loads(meta_file.read_text(encoding="utf-8"))
        return {"track_id": tid, "split": split, "resumed": True, **cached}

    grouped: Dict[str, List[np.ndarray]] = {name: [] for name in STEM_NAMES}
    with zipfile.ZipFile(zip_path_str, "r") as zf:
        for member_name, raw_stem in members:
            key = str(raw_stem).lower().strip()
            target_stem = DIRECT_STEM_MAP.get(key, "other")
            raw_bytes = zf.read(member_name)
            audio, sr = sf.read(io.BytesIO(raw_bytes), dtype="float32", always_2d=True)
            arr = _to_stereo(audio)
            if sr != sample_rate:
                arr = np.stack(
                    [
                        librosa.resample(arr[0], orig_sr=sr, target_sr=sample_rate),
                        librosa.resample(arr[1], orig_sr=sr, target_sr=sample_rate),
                    ],
                    axis=0,
                ).astype(np.float32)
            grouped[target_stem].append(arr)

    res = _write_packed_track(track_dir, grouped, sample_rate, fmt, subtype)
    if res is None:
        return None
    length, active_stems = res
    return {
        "track_id": tid,
        "split": split,
        "num_frames": int(length),
        "sample_rate": int(sample_rate),
        "active_stems": active_stems,
        "resumed": False,
    }


def _pack_from_zip(
    zip_path: Path,
    out_dir: Path,
    sample_rate: int,
    fmt: str,
    subtype: str,
    val_ratio: float,
    test_ratio: float,
    seed: int,
    max_tracks: Optional[int],
    workers: int,
    split_override: Optional[Dict[str, str]] = None,
    artist_override: Optional[Dict[str, str]] = None,
) -> List[Dict]:
    manifest_tracks: List[Dict] = []
    t0 = time.perf_counter()

    with zipfile.ZipFile(zip_path, "r") as zf:
        track_map, artist_map = _discover_zip_tracks(zf)

    if artist_override:
        for tid, art in artist_override.items():
            if art and not artist_map.get(tid):
                artist_map[tid] = art

    track_ids = list(track_map.keys())
    if max_tracks is not None:
        track_ids = track_ids[:max_tracks]

    if split_override:
        fallback = assign_splits(track_ids, val_ratio, test_ratio, seed, artist_map=artist_map)
        split_map = {tid: split_override.get(tid, fallback[tid]) for tid in track_ids}
    else:
        split_map = assign_splits(track_ids, val_ratio, test_ratio, seed, artist_map=artist_map)
    total = len(track_ids)
    n_workers = max(1, int(workers))
    print(
        f"Streaming {total} tracks directly from {zip_path} -> {out_dir} "
        f"({fmt}/{subtype}, workers={n_workers})"
    )

    tasks = [
        (str(zip_path), tid, track_map[tid], str(out_dir), sample_rate, fmt, subtype, split_map[tid])
        for tid in track_ids
    ]

    done_count = 0
    if n_workers == 1:
        results_iter = (_pack_single_zip_track(t) for t in tasks)
        for rec in results_iter:
            done_count += 1
            if rec is None:
                continue
            resumed = rec.pop("resumed", False)
            if artist_map.get(rec["track_id"]):
                rec["artist"] = artist_map[rec["track_id"]]
            manifest_tracks.append(rec)
            if done_count % 10 == 0 or done_count == total or done_count == 1:
                elapsed = time.perf_counter() - t0
                eta_min = (total - done_count) * (elapsed / done_count) / 60.0
                tag = "resumed" if resumed else "packed"
                print(
                    f"  [{done_count}/{total}] {tag} {rec['track_id']} "
                    f"({rec['num_frames'] / sample_rate:.1f}s, split={rec['split']}) "
                    f"| elapsed={elapsed / 60:.1f}m | eta={eta_min:.1f}m"
                )
    else:
        with concurrent.futures.ProcessPoolExecutor(max_workers=n_workers) as ex:
            for rec in ex.map(_pack_single_zip_track, tasks):
                done_count += 1
                if rec is None:
                    continue
                resumed = rec.pop("resumed", False)
                if artist_map.get(rec["track_id"]):
                    rec["artist"] = artist_map[rec["track_id"]]
                manifest_tracks.append(rec)
                if done_count % 10 == 0 or done_count == total or done_count == 1:
                    elapsed = time.perf_counter() - t0
                    eta_min = (total - done_count) * (elapsed / done_count) / 60.0
                    tag = "resumed" if resumed else "packed"
                    print(
                        f"  [{done_count}/{total}] {tag} {rec['track_id']} "
                        f"({rec['num_frames'] / sample_rate:.1f}s, split={rec['split']}) "
                        f"| elapsed={elapsed / 60:.1f}m | eta={eta_min:.1f}m"
                    )

    manifest_tracks.sort(key=lambda r: r["track_id"])
    return manifest_tracks


def _pack_from_dir(
    moisesdb_path: str,
    out_dir: Path,
    sample_rate: int,
    fmt: str,
    subtype: str,
    val_ratio: float,
    test_ratio: float,
    seed: int,
    max_tracks: Optional[int],
) -> List[Dict]:
    try:
        from moisesdb.dataset import MoisesDB
    except ImportError as exc:
        raise SystemExit(
            "moisesdb is not installed. Run: pip install git+https://github.com/moises-ai/moises-db.git "
            "(or pass --zip-path instead)."
        ) from exc

    db = MoisesDB(data_path=moisesdb_path, sample_rate=sample_rate)
    total = len(db) if max_tracks is None else min(len(db), max_tracks)
    track_ids = [str(db[i].id) for i in range(total)]
    artist_map = {str(db[i].id): str(getattr(db[i], "artist", "") or "") for i in range(total)}
    split_map = assign_splits(track_ids, val_ratio, test_ratio, seed, artist_map=artist_map)

    manifest_tracks: List[Dict] = []
    print(f"Packing {total} MoisesDB tracks from {moisesdb_path} -> {out_dir} ({fmt}/{subtype})")
    for i in range(total):
        track = db[i]
        tid = str(track.id)
        track_dir = out_dir / tid

        grouped: Dict[str, List[np.ndarray]] = {name: [] for name in STEM_NAMES}
        for raw_name, raw_audio in track.stems.items():
            key = str(raw_name).lower().strip()
            target_stem = DIRECT_STEM_MAP.get(key, "other")
            grouped[target_stem].append(_to_stereo(raw_audio))

        res = _write_packed_track(track_dir, grouped, sample_rate, fmt, subtype)
        if res is None:
            print(f"  [skip] {tid}: no audio stems")
            continue

        length, active_stems = res
        manifest_tracks.append(
            {
                "track_id": tid,
                "split": split_map[tid],
                "num_frames": int(length),
                "sample_rate": int(sample_rate),
                "active_stems": active_stems,
            }
        )
        if (i + 1) % 10 == 0 or (i + 1) == total:
            print(f"  [{i + 1}/{total}] packed {tid} ({length / sample_rate:.1f}s, split={split_map[tid]})")

    return manifest_tracks


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Pack MoisesDB into compact 6-stem FLAC/WAV tracks.")
    src = p.add_mutually_exclusive_group(required=True)
    src.add_argument("--zip-path", type=str, help="Path to moisesdb.zip (streams directly, zero extraction).")
    src.add_argument("--moisesdb-path", type=str, help="Root folder of already-extracted MoisesDB.")
    p.add_argument("--output-dir", type=str, required=True, help="Destination directory for packed 6-stem tracks.")
    p.add_argument("--sample-rate", type=int, default=SAMPLE_RATE)
    p.add_argument("--format", type=str, choices=["flac", "wav"], default="flac")
    p.add_argument("--subtype", type=str, default="PCM_16", help="SoundFile subtype (default: PCM_16).")
    p.add_argument("--val-ratio", type=float, default=0.1)
    p.add_argument("--test-ratio", type=float, default=0.1)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--max-tracks", type=int, default=None, help="Optional cap for quick subset packing.")
    p.add_argument("--workers", type=int, default=min(4, os.cpu_count() or 1), help="Parallel worker processes for --zip-path.")
    p.add_argument("--split-from-manifest", type=str, default=None, help="Preserve exact train/val/test splits & artist metadata from an existing manifest.json.")
    p.add_argument("--tar-out", type=str, default=None, help="Optional .tar archive path (e.g. on Google Drive).")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    split_override: Optional[Dict[str, str]] = None
    artist_override: Optional[Dict[str, str]] = None
    if args.split_from_manifest:
        ref_manifest = json.loads(Path(args.split_from_manifest).read_text(encoding="utf-8"))
        split_override = {str(t["track_id"]): str(t["split"]) for t in ref_manifest.get("tracks", [])}
        artist_override = {
            str(t["track_id"]): str(t["artist"])
            for t in ref_manifest.get("tracks", [])
            if t.get("artist")
        }
        print(f"Loaded split assignments for {len(split_override)} tracks from {args.split_from_manifest}")

    if args.zip_path:
        manifest_tracks = _pack_from_zip(
            zip_path=Path(args.zip_path),
            out_dir=out_dir,
            sample_rate=args.sample_rate,
            fmt=args.format,
            subtype=args.subtype,
            val_ratio=args.val_ratio,
            test_ratio=args.test_ratio,
            seed=args.seed,
            max_tracks=args.max_tracks,
            workers=args.workers,
            split_override=split_override,
            artist_override=artist_override,
        )
    else:
        manifest_tracks = _pack_from_dir(
            moisesdb_path=args.moisesdb_path,
            out_dir=out_dir,
            sample_rate=args.sample_rate,
            fmt=args.format,
            subtype=args.subtype,
            val_ratio=args.val_ratio,
            test_ratio=args.test_ratio,
            seed=args.seed,
            max_tracks=args.max_tracks,
        )

    manifest = {
        "sample_rate": int(args.sample_rate),
        "format": args.format,
        "stems": list(STEM_NAMES),
        "stem_mapping": dict(DIRECT_STEM_MAP),
        "tracks": manifest_tracks,
    }
    manifest_path = out_dir / "manifest.json"
    with manifest_path.open("w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)

    split_counts = {s: sum(1 for t in manifest_tracks if t["split"] == s) for s in ("train", "val", "test")}
    print(f"Wrote {manifest_path} ({len(manifest_tracks)} tracks, splits={split_counts}).")

    if args.tar_out:
        tar_path = Path(args.tar_out)
        tar_path.parent.mkdir(parents=True, exist_ok=True)
        print(f"Archiving {out_dir} -> {tar_path} ...")
        with tarfile.open(tar_path, "w") as tar:
            tar.add(out_dir, arcname=".")
        print(f"Done! Archive size: {tar_path.stat().st_size / (1024 ** 3):.2f} GB")


if __name__ == "__main__":
    main()
