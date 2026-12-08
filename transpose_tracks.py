"""Batch-transpose MuseScore (.mscz) tracks across 12 chromatic keys.

Applies shifts 0, m1..m6 (-1..-6 semitones), and p1..p5 (+1..+5 semitones)
to all .mscz tracks in the target directories (default: move/vocal and
move/novocal) and exports full scores plus individual instrument parts in the
exact directory layout of `alone-again-naturally-gilbert-osullivan`:

    <track_name>/<shift>/<prefix><track_name>.{mscz,mid,musicxml,wav}
    <track_name>/<shift>/<prefix><track_name>-<Part>.{mid,musicxml,wav}

where <prefix> is "" for shift `0` and "<shift>_" otherwise.
"""

from __future__ import annotations

import argparse
import base64
import concurrent.futures
from dataclasses import dataclass
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
import threading
from typing import Dict, Iterable, List, Optional, Sequence, Tuple


DEFAULT_MUSESCORE = r"C:\Program Files\MuseScore 4\bin\MuseScore4.exe"
DEFAULT_TARGET_DIRS = ("move/vocal", "move/novocal")


@dataclass(frozen=True)
class ShiftSpec:
    name: str
    prefix: str
    direction: Optional[str]  # "up", "down", or None for original ("0")
    interval: int             # MuseScore internal transposeInterval enum index


# Verified against reference `alone-again-naturally-gilbert-osullivan`:
# MuseScore internal transposeInterval indices: 1=m2, 4=M2, 7=m3, 8=M3, 11=P4, 12=A4.
SHIFT_SPECS: Dict[str, ShiftSpec] = {
    "0":  ShiftSpec("0",  "",    None,   0),
    "m1": ShiftSpec("m1", "m1_", "down", 1),
    "m2": ShiftSpec("m2", "m2_", "down", 4),
    "m3": ShiftSpec("m3", "m3_", "down", 7),
    "m4": ShiftSpec("m4", "m4_", "down", 8),
    "m5": ShiftSpec("m5", "m5_", "down", 11),
    "m6": ShiftSpec("m6", "m6_", "down", 12),
    "p1": ShiftSpec("p1", "p1_", "up",   1),
    "p2": ShiftSpec("p2", "p2_", "up",   4),
    "p3": ShiftSpec("p3", "p3_", "up",   7),
    "p4": ShiftSpec("p4", "p4_", "up",   8),
    "p5": ShiftSpec("p5", "p5_", "up",   11),
}
DEFAULT_SHIFTS = tuple(SHIFT_SPECS.keys())

_PRINT_LOCK = threading.Lock()


def log(msg: str) -> None:
    with _PRINT_LOCK:
        print(msg, flush=True)


def split_cli_list(values: Optional[Iterable[str]]) -> List[str]:
    """Allow both space-separated and comma-separated CLI list arguments."""
    if not values:
        return []
    items: List[str] = []
    for value in values:
        for part in value.split(","):
            stripped = part.strip()
            if stripped:
                items.append(stripped)
    return items


def resolve_path(raw: str, base_dir: Path) -> Path:
    p = Path(raw)
    return p if p.is_absolute() else (base_dir / p).resolve()


def sanitize_part_name(name: str) -> str:
    cleaned = re.sub(r"\s+", "_", name.strip())
    cleaned = re.sub(r'[\\/:*?"<>|]', "_", cleaned)
    return cleaned or "Part"


def is_nonempty_file(path: Path) -> bool:
    return path.is_file() and path.stat().st_size > 0


def run_musescore(musescore_exe: str, args: Sequence[str]) -> subprocess.CompletedProcess[bytes]:
    proc = subprocess.run(
        [musescore_exe, *args],
        capture_output=True,
        check=False,
    )
    if proc.returncode != 0:
        stderr = proc.stderr.decode("utf-8", errors="replace").strip()
        stdout = proc.stdout.decode("utf-8", errors="replace").strip()
        detail = stderr or stdout or "(no output)"
        raise RuntimeError(
            f"MuseScore exited with code {proc.returncode} for args {list(args)}: {detail}"
        )
    return proc


def extract_parts(
    musescore_exe: str, mscz_path: Path, temp_dir: Path
) -> List[Tuple[str, Path]]:
    """Run `--score-parts` and decode each part's standalone .mscz into `temp_dir`."""
    proc = run_musescore(musescore_exe, ["--score-parts", str(mscz_path)])
    raw_stdout = proc.stdout.decode("utf-8", errors="strict").strip()
    if not raw_stdout:
        raise RuntimeError(f"MuseScore --score-parts returned empty output for {mscz_path}")

    # MuseScore can occasionally emit log lines before JSON; locate the JSON object.
    json_start = raw_stdout.find("{")
    if json_start == -1:
        raise RuntimeError(f"Unexpected --score-parts output for {mscz_path}: {raw_stdout[:200]}")
    data = json.loads(raw_stdout[json_start:])

    raw_parts = data.get("parts") or []
    parts_bin = data.get("partsBin") or []
    if len(raw_parts) != len(parts_bin):
        raise RuntimeError(
            f"Mismatched parts ({len(raw_parts)}) vs partsBin ({len(parts_bin)}) for {mscz_path}"
        )

    used_names: set[str] = set()
    extracted: List[Tuple[str, Path]] = []
    for idx, (raw_name, b64_mscz) in enumerate(zip(raw_parts, parts_bin)):
        base_name = sanitize_part_name(str(raw_name))
        safe_name = base_name
        suffix = 2
        while safe_name in used_names:
            safe_name = f"{base_name}_{suffix}"
            suffix += 1
        used_names.add(safe_name)

        part_mscz = temp_dir / f"part_{idx}_{safe_name}.mscz"
        part_mscz.write_bytes(base64.b64decode(b64_mscz))
        extracted.append((safe_name, part_mscz))

    return extracted


def export_wav_atomic(musescore_exe: str, src_mscz: Path, dst_wav: Path) -> None:
    """Export WAV via a `.tmp.wav` sibling and atomically rename on success."""
    tmp_wav = dst_wav.with_name(f"{dst_wav.stem}.tmp{dst_wav.suffix}")
    if tmp_wav.exists():
        tmp_wav.unlink()
    try:
        run_musescore(musescore_exe, ["-o", str(tmp_wav), str(src_mscz)])
        if not is_nonempty_file(tmp_wav):
            raise RuntimeError(f"MuseScore produced empty WAV: {tmp_wav}")
        os.replace(tmp_wav, dst_wav)
    except Exception:
        if tmp_wav.exists():
            tmp_wav.unlink(missing_ok=True)
        raise


@dataclass(frozen=True)
class ShiftTask:
    dir_label: str
    source_file: Path
    track_stem: str
    track_out_root: Path
    spec: ShiftSpec


def process_shift_task(
    task: ShiftTask,
    musescore_exe: str,
    overwrite: bool,
    skip_wav: bool,
) -> None:
    shift_dir = task.track_out_root / task.spec.name
    base_name = f"{task.spec.prefix}{task.track_stem}"
    target_mscz = shift_dir / f"{base_name}.mscz"

    shift_dir.mkdir(parents=True, exist_ok=True)

    with tempfile.TemporaryDirectory(prefix=f"ms_{task.spec.name}_") as tmp_str:
        temp_dir = Path(tmp_str)

        # 1. Create or copy the shifted .mscz score.
        if overwrite or not is_nonempty_file(target_mscz):
            tmp_mscz = shift_dir / f"{base_name}.tmp.mscz"
            if tmp_mscz.exists():
                tmp_mscz.unlink()
            try:
                if task.spec.direction is None:
                    shutil.copy2(task.source_file, tmp_mscz)
                else:
                    payload = json.dumps(
                        {
                            "mode": "by_interval",
                            "direction": task.spec.direction,
                            "transposeInterval": task.spec.interval,
                            "transposeKeySignatures": True,
                            "transposeChordNames": True,
                        },
                        separators=(",", ":"),
                    )
                    run_musescore(
                        musescore_exe,
                        ["--transpose", payload, "-o", str(tmp_mscz), str(task.source_file)],
                    )
                if not is_nonempty_file(tmp_mscz):
                    raise RuntimeError(f"Empty transposed score: {tmp_mscz}")
                os.replace(tmp_mscz, target_mscz)
            except Exception:
                tmp_mscz.unlink(missing_ok=True)
                raise

        # 2. Extract standalone .mscz files for each instrument part.
        parts = extract_parts(musescore_exe, target_mscz, temp_dir)

        # 3. Batch-export missing .mid and .musicxml files via one `-j` job.
        # WAV is exported separately via `-o` because mixing MIDI/XML and WAV
        # in a single `-j` job can crash MuseScore 4 on part scores.
        job_entries: List[dict] = []
        wav_jobs: List[Tuple[Path, Path]] = []

        def queue_exports(src_mscz: Path, out_stem: str) -> None:
            outs: List[str] = []
            for ext in (".mid", ".musicxml"):
                dst = shift_dir / f"{out_stem}{ext}"
                if overwrite or not is_nonempty_file(dst):
                    outs.append(str(dst))
            if outs:
                job_entries.append({"in": str(src_mscz), "out": outs})

            if not skip_wav:
                wav_dst = shift_dir / f"{out_stem}.wav"
                if overwrite or not is_nonempty_file(wav_dst):
                    wav_jobs.append((src_mscz, wav_dst))

        queue_exports(target_mscz, base_name)
        for part_name, part_mscz in parts:
            queue_exports(part_mscz, f"{base_name}-{part_name}")

        if job_entries:
            job_file = temp_dir / "job.json"
            job_file.write_text(json.dumps(job_entries, indent=2), encoding="utf-8")
            run_musescore(musescore_exe, ["-j", str(job_file)])

        # 4. Export audio (.wav) for the full score and each part.
        for src_mscz, wav_dst in wav_jobs:
            export_wav_atomic(musescore_exe, src_mscz, wav_dst)


def discover_tasks(
    base_dir: Path,
    target_dirs: Sequence[str],
    track_filter: Sequence[str],
    shift_names: Sequence[str],
    output_root: Optional[Path],
) -> List[ShiftTask]:
    tasks: List[ShiftTask] = []
    filter_set = set(track_filter)

    for dir_spec in target_dirs:
        resolved_dir = resolve_path(dir_spec, base_dir)
        if not resolved_dir.is_dir():
            log(f"[WARN] Directory not found, skipping: {resolved_dir}")
            continue

        dir_label = resolved_dir.name
        mscz_files = sorted(resolved_dir.glob("*.mscz"), key=lambda p: p.name.lower())
        for mscz_file in mscz_files:
            stem = mscz_file.stem
            if filter_set and stem not in filter_set and mscz_file.name not in filter_set:
                continue

            track_out_root = (
                (output_root / dir_label / stem) if output_root else (resolved_dir / stem)
            )
            for shift_name in shift_names:
                tasks.append(
                    ShiftTask(
                        dir_label=dir_label,
                        source_file=mscz_file,
                        track_stem=stem,
                        track_out_root=track_out_root,
                        spec=SHIFT_SPECS[shift_name],
                    )
                )
    return tasks


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    default_workers = min(4, os.cpu_count() or 1)
    parser = argparse.ArgumentParser(
        description="Batch pitch-shift MuseScore (.mscz) files across 12 keys."
    )
    parser.add_argument(
        "--target-dirs",
        nargs="+",
        default=list(DEFAULT_TARGET_DIRS),
        help="Directories containing .mscz tracks (default: move/vocal move/novocal).",
    )
    parser.add_argument(
        "--musescore",
        default=DEFAULT_MUSESCORE,
        help=f"Path to MuseScore4.exe (default: {DEFAULT_MUSESCORE}).",
    )
    parser.add_argument(
        "--tracks",
        nargs="+",
        default=[],
        help="Optional track stems or filenames to process (space or comma separated).",
    )
    parser.add_argument(
        "--shifts",
        nargs="+",
        default=list(DEFAULT_SHIFTS),
        help="Optional subset of shifts (0, m1..m6, p1..p5). Default: all 12.",
    )
    parser.add_argument(
        "--output-root",
        default="",
        help="Optional alternate output root directory (default: in-place per track).",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=default_workers,
        help=f"Number of parallel MuseScore workers (default: {default_workers}).",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Overwrite existing non-empty output files instead of skipping them.",
    )
    parser.add_argument(
        "--skip-wav",
        action="store_true",
        help="Skip .wav audio rendering (export only .mscz, .mid, .musicxml).",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Preview planned tasks and output paths without running MuseScore.",
    )
    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)
    base_dir = Path(__file__).resolve().parent

    if args.workers < 1:
        print("Error: --workers must be >= 1", file=sys.stderr)
        return 2

    musescore_exe = str(resolve_path(args.musescore, base_dir))
    if not args.dry_run and not Path(musescore_exe).is_file():
        print(f"Error: MuseScore executable not found at: {musescore_exe}", file=sys.stderr)
        return 2

    target_dirs = split_cli_list(args.target_dirs)
    track_filter = split_cli_list(args.tracks)
    shift_names = split_cli_list(args.shifts)
    for s in shift_names:
        if s not in SHIFT_SPECS:
            print(
                f"Error: Unknown shift '{s}'. Valid values: {', '.join(DEFAULT_SHIFTS)}",
                file=sys.stderr,
            )
            return 2

    output_root = resolve_path(args.output_root, base_dir) if args.output_root else None
    tasks = discover_tasks(base_dir, target_dirs, track_filter, shift_names, output_root)
    if not tasks:
        print("No matching .mscz files found to process.")
        return 0

    unique_tracks = len({(t.dir_label, t.source_file) for t in tasks})
    log(
        f"Planned {len(tasks)} task(s) ({unique_tracks} track(s) x {len(shift_names)} shift(s)) "
        f"with workers={args.workers}."
    )

    if args.dry_run:
        for t in tasks:
            shift_dir = t.track_out_root / t.spec.name
            log(f"  [DRY-RUN] {t.dir_label}/{t.track_stem} [{t.spec.name}] -> {shift_dir}")
        return 0

    for root in {t.track_out_root for t in tasks}:
        root.mkdir(parents=True, exist_ok=True)

    failures: List[Tuple[ShiftTask, Exception]] = []
    completed = 0
    total = len(tasks)

    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as executor:
        future_map = {
            executor.submit(
                process_shift_task,
                task,
                musescore_exe,
                args.overwrite,
                args.skip_wav,
            ): task
            for task in tasks
        }

        for future in concurrent.futures.as_completed(future_map):
            task = future_map[future]
            completed += 1
            try:
                future.result()
                log(
                    f"[{completed}/{total}] OK   {task.dir_label}/{task.track_stem} "
                    f"[{task.spec.name}]"
                )
            except Exception as exc:
                failures.append((task, exc))
                log(
                    f"[{completed}/{total}] FAIL {task.dir_label}/{task.track_stem} "
                    f"[{task.spec.name}]: {exc}"
                )

    if failures:
        log(f"\nCompleted with {len(failures)} failure(s):")
        for task, exc in failures:
            log(f"  - {task.dir_label}/{task.track_stem} [{task.spec.name}]: {exc}")
        return 1

    log("Done. All tasks succeeded.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
