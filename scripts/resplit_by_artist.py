"""Rewrite `manifest.json` with a strict artist-disjoint train/val/test split.

Reads only the tiny `<track_id>/data.json` metadata files from `moisesdb.zip`
without re-packing any FLAC audio:
  - `--zip-url <presigned_url>`: fetches only the zip central directory and
    `data.json` files over HTTP `GET` Range requests (~1 MB total, ~5-15s).
  - `--zip-path <local.zip>`: reads `data.json` files from a local zip.

Verifies zero artist overlap across `train`, `val`, and `test`, records
`artist` / `genre` / `song` in `manifest.json`, and optionally backs up the
updated `manifest.json` to Google Drive.
"""

from __future__ import annotations

import argparse
import io
import json
import shutil
import sys
import urllib.request
import zipfile
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.pack_moisesdb import assign_splits
from src.constants import STEM_NAMES


class _HTTPRangeFile(io.RawIOBase):
    """Seekable read-only file over an HTTP URL using GET Range requests (no HEAD)."""

    def __init__(self, url: str, timeout: float = 30.0) -> None:
        self.url = url
        self.timeout = timeout
        self.pos = 0

        try:
            import requests  # type: ignore

            self._session = requests.Session()
        except ImportError:
            self._session = None

        # Single 1-byte GET Range probe works with S3/R2 GetObject presigned URLs
        _, headers = self._fetch_range(0, 0)
        cr = headers.get("Content-Range") or headers.get("content-range")
        if not cr or "/" not in cr:
            raise RuntimeError(
                f"Server did not return a Content-Range header (got headers: {dict(headers)}). "
                "Fall back to downloading the zip and passing --zip-path."
            )
        self.size = int(cr.rsplit("/", 1)[-1])

    def _fetch_range(self, start: int, end: int) -> Tuple[bytes, Dict[str, str]]:
        hdr = {"Range": f"bytes={start}-{end}"}
        if self._session is not None:
            resp = self._session.get(self.url, headers=hdr, timeout=self.timeout)
            resp.raise_for_status()
            return resp.content, dict(resp.headers)

        req = urllib.request.Request(self.url, headers=hdr, method="GET")
        with urllib.request.urlopen(req, timeout=self.timeout) as r:
            return r.read(), dict(r.headers.items())

    def readable(self) -> bool:
        return True

    def seekable(self) -> bool:
        return True

    def tell(self) -> int:
        return self.pos

    def seek(self, offset: int, whence: int = io.SEEK_SET) -> int:
        if whence == io.SEEK_SET:
            new_pos = offset
        elif whence == io.SEEK_CUR:
            new_pos = self.pos + offset
        elif whence == io.SEEK_END:
            new_pos = self.size + offset
        else:
            raise ValueError(f"Unsupported whence: {whence}")
        self.pos = max(0, min(self.size, new_pos))
        return self.pos

    def read(self, n: int = -1) -> bytes:
        if n == 0 or self.pos >= self.size:
            return b""
        end = self.size - 1 if (n is None or n < 0) else min(self.size - 1, self.pos + n - 1)
        data, _ = self._fetch_range(self.pos, end)
        self.pos += len(data)
        return data

    def readinto(self, b: bytearray | memoryview) -> int:
        data = self.read(len(b))
        n = len(data)
        b[:n] = data
        return n


def read_metadata_from_zip(zf: zipfile.ZipFile) -> Dict[str, Dict[str, str]]:
    """Extract `{track_id: {artist, genre, song}}` from every `*/data.json` entry."""
    meta_by_id: Dict[str, Dict[str, str]] = {}
    json_members = [
        name
        for name in zf.namelist()
        if name.replace("\\", "/").endswith("/data.json") and "__MACOSX" not in name
    ]
    print(f"Found {len(json_members)} data.json entries in zip; reading metadata...")

    for i, name in enumerate(json_members, start=1):
        norm = name.replace("\\", "/")
        parts = [p for p in norm.split("/") if p]
        if len(parts) < 2:
            continue
        tid = parts[-2]
        info = json.loads(zf.read(name).decode("utf-8"))
        if not isinstance(info, dict):
            continue
        artist = str(info.get("artist") or "").strip()
        genre = str(info.get("genre") or "").strip()
        song = str(info.get("song") or info.get("name") or "").strip()
        meta_by_id[tid] = {"artist": artist, "genre": genre, "song": song}
        if i % 60 == 0 or i == len(json_members):
            print(f"  [{i}/{len(json_members)}] read metadata")

    return meta_by_id


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Rewrite manifest.json with an artist-disjoint split.")
    src = p.add_mutually_exclusive_group(required=True)
    src.add_argument("--zip-url", type=str, help="Presigned HTTP URL to moisesdb.zip (uses Range GET).")
    src.add_argument("--zip-path", type=str, help="Local path to moisesdb.zip.")
    p.add_argument("--manifest", type=str, required=True, help="Path to existing manifest.json to update.")
    p.add_argument("--backup-to", type=str, default=None, help="Optional Google Drive path to copy updated manifest.json.")
    p.add_argument("--val-ratio", type=float, default=0.1)
    p.add_argument("--test-ratio", type=float, default=0.1)
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    manifest_path = Path(args.manifest)
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Manifest not found: {manifest_path}")

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    tracks: List[Dict] = manifest["tracks"]

    if args.zip_url:
        raw_file = _HTTPRangeFile(args.zip_url)
        print(f"Remote zip size: {raw_file.size / 1e9:.2f} GB (streaming central directory + data.json only)")
        # BufferedReader avoids tiny 30-byte local-header Range GETs
        buf = io.BufferedReader(raw_file, buffer_size=65536)
        with zipfile.ZipFile(buf, "r") as zf:
            meta_by_id = read_metadata_from_zip(zf)
    else:
        with zipfile.ZipFile(args.zip_path, "r") as zf:
            meta_by_id = read_metadata_from_zip(zf)

    track_ids = [str(t["track_id"]) for t in tracks]
    missing_meta = [tid for tid in track_ids if tid not in meta_by_id]
    if missing_meta:
        raise RuntimeError(f"Missing data.json metadata for {len(missing_meta)} tracks (e.g. {missing_meta[:5]})")

    artist_map = {tid: meta_by_id[tid]["artist"] for tid in track_ids}
    empty_artists = [tid for tid, a in artist_map.items() if not a]
    if empty_artists:
        print(f"WARNING: {len(empty_artists)} tracks have empty artist field; falling back to track_id for those.")

    # Pick a deterministic seed (starting from args.seed) that guarantees all 6 stems are present in val & test
    chosen_seed = args.seed
    split_map: Dict[str, str] = {}
    for offset in range(50):
        cand_seed = args.seed + offset
        cand_map = assign_splits(track_ids, args.val_ratio, args.test_ratio, cand_seed, artist_map=artist_map)
        stem_ok = True
        for sp in ("train", "val", "test"):
            sp_tracks = [t for t in tracks if cand_map[str(t["track_id"])] == sp]
            if not sp_tracks:
                stem_ok = False
                break
            for stem in STEM_NAMES:
                if not any(t.get("active_stems", {}).get(stem, False) for t in sp_tracks):
                    stem_ok = False
                    break
        if stem_ok:
            chosen_seed = cand_seed
            split_map = cand_map
            break

    if not split_map:
        raise RuntimeError("Could not find an artist-disjoint split containing all 6 stems in every split.")

    # Verify strict 0% artist overlap across train / val / test
    artists_by_split: Dict[str, Set[str]] = defaultdict(set)
    for t in tracks:
        tid = str(t["track_id"])
        info = meta_by_id[tid]
        t["artist"] = info["artist"]
        t["genre"] = info["genre"]
        t["song"] = info["song"]
        t["split"] = split_map[tid]
        key = (info["artist"] or tid).strip().lower()
        artists_by_split[t["split"]].add(key)

    overlap_tv = artists_by_split["train"] & artists_by_split["val"]
    overlap_tt = artists_by_split["train"] & artists_by_split["test"]
    overlap_vt = artists_by_split["val"] & artists_by_split["test"]
    assert not overlap_tv and not overlap_tt and not overlap_vt, (
        f"Artist overlap detected! train&val={overlap_tv}, train&test={overlap_tt}, val&test={overlap_vt}"
    )

    manifest["split_strategy"] = "artist_disjoint"
    manifest["split_seed"] = chosen_seed
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    if args.backup_to:
        backup_path = Path(args.backup_to)
        backup_path.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(manifest_path, backup_path)
        print(f"Backed up artist-disjoint manifest -> {backup_path}")

    print(f"\n=== Artist-Disjoint Split Verified (seed={chosen_seed}) ===")
    for sp in ("train", "val", "test"):
        sp_tracks = [t for t in tracks if t["split"] == sp]
        stem_counts = {s: sum(1 for t in sp_tracks if t.get("active_stems", {}).get(s, False)) for s in STEM_NAMES}
        print(f"  {sp:5s}: {len(sp_tracks):3d} tracks | {len(artists_by_split[sp]):2d} unique artists | active stems={stem_counts}")
    print("  Artist overlap (train/val/test): 0 / 0 / 0  [VERIFIED]")


if __name__ == "__main__":
    main()
