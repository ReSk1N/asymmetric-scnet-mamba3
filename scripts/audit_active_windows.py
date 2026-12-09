"""Fast O(N) active-window auditor for pre-packed 6-stem MoisesDB datasets.

Scans each stem file once using cumulative sum-of-squares (`np.cumsum`) to
record verified active window start positions (in sample frames) where each
weak stem (`other`, `guitar`, `piano`) has sustained audible energy.

Writes `active_windows` directly into `<data_dir>/manifest.json` and optionally
backs up the updated manifest to Google Drive.

Example:
    python scripts/audit_active_windows.py \
        --data-dir /content/moisesdb_6stem \
        --window-seconds 6.0 \
        --step-seconds 2.0 \
        --backup-to /content/drive/MyDrive/moisesdb_6stem_manifest_artist.json
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
import shutil
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import soundfile as sf

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.constants import SAMPLE_RATE

DEFAULT_AUDIT_STEMS = ("other", "guitar", "piano")


def _find_active_starts(
    audio: np.ndarray,
    win_samples: int,
    step_samples: int,
    sub_samples: int,
    min_rms: float,
    min_sub_rms: float,
    min_sub_ratio: float,
) -> List[int]:
    """Return start sample indices with sustained RMS >= min_rms in O(N) time."""
    if audio.ndim == 1:
        energy = audio.astype(np.float64) ** 2
    else:
        energy = np.mean(audio.astype(np.float64) ** 2, axis=1)

    total = len(energy)
    if total == 0:
        return []
    if total < win_samples:
        rms = float(np.sqrt(np.mean(energy)))
        return [0] if rms >= min_rms else []

    cs = np.empty(total + 1, dtype=np.float64)
    cs[0] = 0.0
    np.cumsum(energy, out=cs[1:])

    min_ms = min_rms * min_rms
    min_sub_ms = min_sub_rms * min_sub_rms
    n_sub = max(1, win_samples // sub_samples)

    starts: List[int] = []
    max_start = total - win_samples
    for s in range(0, max_start + 1, step_samples):
        win_ms = (cs[s + win_samples] - cs[s]) / float(win_samples)
        if win_ms < min_ms:
            continue
        # Verify sustained activity across 0.5s sub-frames (rejects single stray clicks)
        active_sub = 0
        for j in range(n_sub):
            a = s + j * sub_samples
            b = a + sub_samples
            if (cs[b] - cs[a]) / float(sub_samples) >= min_sub_ms:
                active_sub += 1
        if (active_sub / float(n_sub)) >= min_sub_ratio:
            starts.append(int(s))

    return starts


def _audit_track(
    task: Tuple[str, Dict, str, Tuple[str, ...], int, int, int, float, float, float],
) -> Tuple[str, Dict[str, List[int]]]:
    data_dir_str, meta, ext, audit_stems, win_s, step_s, sub_s, min_rms, min_sub_rms, min_ratio = task
    data_dir = Path(data_dir_str)
    tid = str(meta["track_id"])
    active_flags = meta.get("active_stems", {})
    windows: Dict[str, List[int]] = {}

    for stem in audit_stems:
        if not active_flags.get(stem, True):
            windows[stem] = []
            continue
        p = data_dir / tid / f"{stem}.{ext}"
        if not p.is_file():
            windows[stem] = []
            continue
        audio, _ = sf.read(str(p), dtype="float32", always_2d=True)
        windows[stem] = _find_active_starts(audio, win_s, step_s, sub_s, min_rms, min_sub_rms, min_ratio)

    return tid, windows


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Audit active window timestamps for weak-stem training.")
    p.add_argument("--data-dir", type=str, required=True, help="Pre-packed 6-stem dataset directory.")
    p.add_argument("--window-seconds", type=float, default=6.0)
    p.add_argument("--step-seconds", type=float, default=2.0)
    p.add_argument("--min-rms", type=float, default=2.5e-3, help="Minimum window RMS (~ -52 dBFS).")
    p.add_argument("--min-sub-rms", type=float, default=1.5e-3, help="Minimum 0.5s sub-frame RMS.")
    p.add_argument("--min-sub-ratio", type=float, default=0.30, help="Min fraction of active 0.5s sub-frames.")
    p.add_argument("--workers", type=int, default=min(6, os.cpu_count() or 2))
    p.add_argument("--backup-to", type=str, default=None, help="Optional Drive path to back up updated manifest.json.")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    data_dir = Path(args.data_dir)
    manifest_path = data_dir / "manifest.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Manifest not found: {manifest_path}")

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    sr = int(manifest.get("sample_rate", SAMPLE_RATE))
    ext = manifest.get("format", "flac")
    tracks: List[Dict] = manifest["tracks"]

    win_s = int(round(args.window_seconds * sr))
    step_s = max(1, int(round(args.step_seconds * sr)))
    sub_s = max(1, int(round(0.5 * sr)))
    audit_stems = DEFAULT_AUDIT_STEMS

    t0 = time.perf_counter()
    tasks = [
        (
            str(data_dir),
            meta,
            ext,
            audit_stems,
            win_s,
            step_s,
            sub_s,
            args.min_rms,
            args.min_sub_rms,
            args.min_sub_ratio,
        )
        for meta in tracks
    ]

    results: Dict[str, Dict[str, List[int]]] = {}
    n_workers = max(1, int(args.workers))
    print(f"Auditing {len(tracks)} tracks for {audit_stems} active windows (workers={n_workers})...")
    with concurrent.futures.ProcessPoolExecutor(max_workers=n_workers) as ex:
        for idx, (tid, windows) in enumerate(ex.map(_audit_track, tasks), start=1):
            results[tid] = windows
            if idx % 60 == 0 or idx == len(tracks):
                print(f"  [{idx}/{len(tracks)}] audited ({time.perf_counter() - t0:.1f}s)")

    for meta in tracks:
        meta["active_windows"] = results[str(meta["track_id"])]

    manifest["active_windows_config"] = {
        "window_seconds": args.window_seconds,
        "step_seconds": args.step_seconds,
        "min_rms": args.min_rms,
        "min_sub_rms": args.min_sub_rms,
        "min_sub_ratio": args.min_sub_ratio,
        "stems": list(audit_stems),
    }
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    if args.backup_to:
        backup = Path(args.backup_to)
        backup.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(manifest_path, backup)
        print(f"Backed up audited manifest -> {backup}")

    for sp in ("train", "val", "test"):
        sp_tracks = [t for t in tracks if t.get("split") == sp]
        summary = {}
        for s in audit_stems:
            n_tracks_with_win = sum(1 for t in sp_tracks if t.get("active_windows", {}).get(s))
            n_total_win = sum(len(t.get("active_windows", {}).get(s, [])) for t in sp_tracks)
            summary[s] = f"{n_tracks_with_win} tracks / {n_total_win} windows"
        print(f"  [{sp:5s}] {summary}")
    print(f"Audit complete in {time.perf_counter() - t0:.1f}s.")


if __name__ == "__main__":
    main()
