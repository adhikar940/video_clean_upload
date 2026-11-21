"""
MP4 Buffer Remover — Sansad TV / OBS Recording Cleaner
=======================================================
Takes a recorded MP4 file, detects buffering/frozen segments using frame
analysis + optional spinner template matching, then produces:

  output_folder/
  ├── clean_video.mp4          ← original video with all buffering removed
  ├── deleted_segments.mp4     ← only the removed (buffering) parts stitched together
  ├── timings.json             ← machine-readable log of every removed segment
  └── timings.csv              ← human-readable version of the same

Requirements:
    pip install opencv-python numpy rich

Optional (faster/more accurate spinner detection):
    pip install scikit-image

Usage:
    python mp4_buffer_remover.py recording.mp4
    python mp4_buffer_remover.py recording.mp4 --spinner spinner_template.png
    python mp4_buffer_remover.py recording.mp4 --threshold 12 --min-duration 1.5
    python mp4_buffer_remover.py recording.mp4 --no-deleted  (skip building deleted video)
"""

import cv2
import numpy as np
import json
import csv
import os
import sys
import argparse
import subprocess
import shutil
import tempfile
from pathlib import Path
from datetime import datetime, timedelta

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from utils.integrations import flush_telemetry, observe, publish_directory

try:
    from rich.console import Console
    from rich.progress import Progress, BarColumn, TextColumn, TimeElapsedColumn, MofNCompleteColumn
    from rich.table import Table
    from rich import print as rprint
    RICH = True
    console = Console()
except ImportError:
    RICH = False
    class Console:
        def print(self, *a, **kw): print(*a)
        def rule(self, *a, **kw): print("─" * 60)
    console = Console()

try:
    from skimage.metrics import structural_similarity as ssim
    SSIM_AVAILABLE = True
except ImportError:
    SSIM_AVAILABLE = False


# ══════════════════════════════════════════════════════════════════════════════
#  DEFAULTS — override via CLI args
# ══════════════════════════════════════════════════════════════════════════════
DEFAULTS = {
    "pixel_threshold":    10,    # mean pixel diff below this = frozen frame
    "min_freeze_secs":    1.2,   # minimum consecutive frozen seconds to count as buffering
    "spinner_threshold":  0.72,  # template match score above this = spinner detected
    "sample_every_n":     3,     # analyse every Nth frame (speed vs accuracy trade-off)
    "output_dir":         None,  # defaults to <input_stem>_cleaned/
}


def fmt_ts(seconds: float) -> str:
    """Format seconds as HH:MM:SS.mmm"""
    ms = int((seconds % 1) * 1000)
    s = int(seconds)
    h, rem = divmod(s, 3600)
    m, sec = divmod(rem, 60)
    return f"{h:02d}:{m:02d}:{sec:02d}.{ms:03d}"


def seconds_to_ffmpeg(seconds: float) -> str:
    """Format for ffmpeg -ss / -t args"""
    return f"{seconds:.3f}"


def load_spinner_template(path: str):
    """Load and preprocess spinner template for template matching."""
    if not path or not os.path.exists(path):
        return None
    tpl = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
    if tpl is None:
        console.print(f"[yellow]Warning: could not load spinner template: {path}[/yellow]" if RICH else f"Warning: could not load spinner template: {path}")
        return None
    tpl = cv2.GaussianBlur(tpl, (3, 3), 0)
    console.print(f"[green]Loaded spinner template: {path} ({tpl.shape[1]}×{tpl.shape[0]}px)[/green]" if RICH else f"Loaded spinner template: {path}")
    return tpl


def frame_is_frozen(prev_gray, curr_gray, threshold: int) -> tuple[bool, float]:
    """Returns (is_frozen, diff_score) comparing two grayscale frames."""
    diff = float(np.mean(np.abs(curr_gray.astype(np.int16) - prev_gray.astype(np.int16))))
    return diff < threshold, diff


def frame_has_spinner(gray_frame, template, threshold: float) -> tuple[bool, float]:
    """Template matching — returns (spinner_found, score)."""
    if template is None:
        return False, 0.0
    if gray_frame.shape[0] < template.shape[0] or gray_frame.shape[1] < template.shape[1]:
        return False, 0.0
    result = cv2.matchTemplate(gray_frame, template, cv2.TM_CCOEFF_NORMED)
    _, max_val, _, _ = cv2.minMaxLoc(result)
    return max_val >= threshold, float(max_val)


def detect_buffer_segments(
    video_path: str,
    pixel_threshold: int,
    min_freeze_secs: float,
    spinner_template,
    spinner_threshold: float,
    sample_every_n: int,
) -> list[dict]:
    """
    Scan the video and return a list of buffering segments:
    [{"start": float, "end": float, "type": "freeze"|"spinner", "frames": int}, ...]
    """
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video: {video_path}")

    fps        = cap.get(cv2.CAP_PROP_FPS) or 25.0
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    duration   = total_frames / fps

    console.print(f"  FPS: {fps:.2f}  |  Frames: {total_frames:,}  |  Duration: {fmt_ts(duration)}")

    segments        = []
    freeze_start    = None
    freeze_type     = None
    freeze_frame_count = 0
    prev_gray       = None
    frame_idx       = 0

    if RICH:
        progress = Progress(
            TextColumn("[cyan]Analysing[/cyan]"),
            BarColumn(),
            MofNCompleteColumn(),
            TextColumn("{task.percentage:>3.0f}%"),
            TimeElapsedColumn(),
        )
        task = progress.add_task("scan", total=total_frames)
        progress.start()

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        frame_idx += 1
        ts = frame_idx / fps

        if RICH:
            progress.update(task, advance=1)

        # Only analyse every Nth frame for speed
        if frame_idx % sample_every_n != 0:
            continue

        curr_gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        curr_gray = cv2.GaussianBlur(curr_gray, (3, 3), 0)

        detected_frozen = False
        detection_type  = "freeze"

        # ── Method 1: Spinner template match (higher confidence) ──
        if spinner_template is not None:
            has_spinner, score = frame_has_spinner(curr_gray, spinner_template, spinner_threshold)
            if has_spinner:
                detected_frozen = True
                detection_type  = "spinner"

        # ── Method 2: Pixel diff fallback ──
        if not detected_frozen and prev_gray is not None:
            is_frozen, _ = frame_is_frozen(prev_gray, curr_gray, pixel_threshold)
            if is_frozen:
                detected_frozen = True
                detection_type  = "freeze"

        # ── State machine ──
        if detected_frozen:
            if freeze_start is None:
                freeze_start       = ts - (sample_every_n / fps)  # back-date slightly
                freeze_type        = detection_type
                freeze_frame_count = 1
            else:
                freeze_frame_count += 1
                # Upgrade to spinner if we find one mid-freeze
                if detection_type == "spinner":
                    freeze_type = "spinner"
        else:
            if freeze_start is not None:
                freeze_end      = ts
                freeze_duration = freeze_end - freeze_start
                if freeze_duration >= min_freeze_secs:
                    segments.append({
                        "start":        round(freeze_start, 3),
                        "end":          round(freeze_end, 3),
                        "duration":     round(freeze_duration, 3),
                        "start_ts":     fmt_ts(freeze_start),
                        "end_ts":       fmt_ts(freeze_end),
                        "duration_ts":  fmt_ts(freeze_duration),
                        "type":         freeze_type,
                        "frames":       freeze_frame_count,
                    })
                freeze_start       = None
                freeze_type        = None
                freeze_frame_count = 0

        prev_gray = curr_gray

    # Close out any freeze still running at end of file
    if freeze_start is not None:
        freeze_end      = total_frames / fps
        freeze_duration = freeze_end - freeze_start
        if freeze_duration >= min_freeze_secs:
            segments.append({
                "start":       round(freeze_start, 3),
                "end":         round(freeze_end, 3),
                "duration":    round(freeze_duration, 3),
                "start_ts":    fmt_ts(freeze_start),
                "end_ts":      fmt_ts(freeze_end),
                "duration_ts": fmt_ts(freeze_duration),
                "type":        freeze_type,
                "frames":      freeze_frame_count,
            })

    if RICH:
        progress.stop()

    cap.release()
    return segments, duration, fps, total_frames


def build_clean_segment_list(total_duration: float, buffer_segs: list[dict]) -> list[dict]:
    """Invert the buffering segments to get the clean (kept) segments."""
    clean = []
    cursor = 0.0
    for seg in sorted(buffer_segs, key=lambda s: s["start"]):
        if seg["start"] > cursor + 0.05:
            clean.append({"start": cursor, "end": seg["start"]})
        cursor = seg["end"]
    if cursor < total_duration - 0.05:
        clean.append({"start": cursor, "end": total_duration})
    return clean


def ffmpeg_concat_segments(video_path: str, segments: list[dict], output_path: str, label: str):
    """Use ffmpeg to cut and concatenate segments into one output file."""
    if not segments:
        console.print(f"  [yellow]No {label} segments — skipping[/yellow]" if RICH else f"  No {label} segments — skipping")
        return False

    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        raise RuntimeError("ffmpeg not found in PATH. Install ffmpeg first.")

    tmp_dir    = tempfile.mkdtemp(prefix="mp4_buffer_")
    list_file  = os.path.join(tmp_dir, "segments.txt")
    part_files = []

    try:
        for i, seg in enumerate(segments):
            duration = seg["end"] - seg["start"]
            if duration < 0.1:
                continue
            part = os.path.join(tmp_dir, f"part_{i:04d}.mp4")
            cmd = [
                ffmpeg, "-y",
                "-ss", seconds_to_ffmpeg(seg["start"]),
                "-i", video_path,
                "-t",  seconds_to_ffmpeg(duration),
                "-c",  "copy",
                "-avoid_negative_ts", "make_zero",
                part
            ]
            result = subprocess.run(cmd, capture_output=True, text=True)
            if result.returncode == 0 and os.path.exists(part) and os.path.getsize(part) > 1000:
                part_files.append(part)

        if not part_files:
            console.print(f"  [red]No valid parts cut for {label}[/red]" if RICH else f"  No valid parts cut for {label}")
            return False

        with open(list_file, "w") as f:
            for pf in part_files:
                f.write(f"file '{pf}'\n")

        cmd = [
            ffmpeg, "-y",
            "-f", "concat",
            "-safe", "0",
            "-i", list_file,
            "-c", "copy",
            output_path
        ]
        result = subprocess.run(cmd, capture_output=True, text=True)
        if result.returncode != 0:
            console.print(f"  [red]ffmpeg concat failed:[/red]\n{result.stderr[-600:]}" if RICH else f"  ffmpeg concat failed:\n{result.stderr[-600:]}")
            return False

        size_mb = os.path.getsize(output_path) / (1024 * 1024)
        console.print(f"  [green]✓ {label}: {output_path} ({size_mb:.1f} MB)[/green]" if RICH else f"  OK: {output_path} ({size_mb:.1f} MB)")
        return True

    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


def write_timings_json(output_dir: str, buffer_segs: list[dict], meta: dict):
    """Write structured JSON timings file."""
    path = os.path.join(output_dir, "timings.json")
    payload = {
        "generated_at":          datetime.now().isoformat(),
        "source_file":           meta["source_file"],
        "source_duration_secs":  meta["total_duration"],
        "source_duration_ts":    fmt_ts(meta["total_duration"]),
        "fps":                   meta["fps"],
        "total_frames":          meta["total_frames"],
        "total_buffering_secs":  round(sum(s["duration"] for s in buffer_segs), 3),
        "total_buffering_ts":    fmt_ts(sum(s["duration"] for s in buffer_segs)),
        "segments_removed":      len(buffer_segs),
        "detection_config": {
            "pixel_threshold":   meta["pixel_threshold"],
            "min_freeze_secs":   meta["min_freeze_secs"],
            "spinner_template":  meta["spinner_template"],
            "spinner_threshold": meta["spinner_threshold"],
            "sample_every_n":    meta["sample_every_n"],
        },
        "removed_segments": buffer_segs,
    }
    with open(path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)
    console.print(f"  [green]✓ timings.json → {path}[/green]" if RICH else f"  OK: {path}")
    return path


def write_timings_csv(output_dir: str, buffer_segs: list[dict]):
    """Write human-readable CSV timings file."""
    path = os.path.join(output_dir, "timings.csv")
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=[
            "segment_no", "start_ts", "end_ts", "duration_ts",
            "start_secs", "end_secs", "duration_secs", "type", "frames_sampled"
        ])
        writer.writeheader()
        for i, seg in enumerate(buffer_segs, 1):
            writer.writerow({
                "segment_no":     i,
                "start_ts":       seg["start_ts"],
                "end_ts":         seg["end_ts"],
                "duration_ts":    seg["duration_ts"],
                "start_secs":     seg["start"],
                "end_secs":       seg["end"],
                "duration_secs":  seg["duration"],
                "type":           seg["type"],
                "frames_sampled": seg["frames"],
            })
    console.print(f"  [green]✓ timings.csv  → {path}[/green]" if RICH else f"  OK: {path}")
    return path


def print_summary(buffer_segs: list[dict], total_duration: float, output_dir: str):
    """Print a nice summary table."""
    total_removed = sum(s["duration"] for s in buffer_segs)
    clean_duration = total_duration - total_removed
    pct_removed = (total_removed / total_duration * 100) if total_duration > 0 else 0

    console.rule("[bold]Summary[/bold]" if RICH else "Summary")

    if RICH:
        t = Table(show_header=False, box=None, padding=(0, 2))
        t.add_row("Source duration",   fmt_ts(total_duration))
        t.add_row("Buffering removed", f"[red]{fmt_ts(total_removed)}[/red] ({pct_removed:.1f}%)")
        t.add_row("Clean duration",    f"[green]{fmt_ts(clean_duration)}[/green]")
        t.add_row("Segments removed",  str(len(buffer_segs)))
        t.add_row("Output folder",     output_dir)
        console.print(t)
    else:
        print(f"  Source duration   : {fmt_ts(total_duration)}")
        print(f"  Buffering removed : {fmt_ts(total_removed)} ({pct_removed:.1f}%)")
        print(f"  Clean duration    : {fmt_ts(clean_duration)}")
        print(f"  Segments removed  : {len(buffer_segs)}")
        print(f"  Output folder     : {output_dir}")

    if buffer_segs:
        print()
        if RICH:
            t2 = Table(title="Removed segments", show_lines=True)
            t2.add_column("#",        style="dim", width=4)
            t2.add_column("Start",    style="cyan")
            t2.add_column("End",      style="cyan")
            t2.add_column("Duration", style="red")
            t2.add_column("Type",     style="yellow")
            for i, seg in enumerate(buffer_segs, 1):
                t2.add_row(str(i), seg["start_ts"], seg["end_ts"], seg["duration_ts"], seg["type"])
            console.print(t2)
        else:
            print(f"  {'#':<4} {'Start':<14} {'End':<14} {'Duration':<12} Type")
            print("  " + "-" * 58)
            for i, seg in enumerate(buffer_segs, 1):
                print(f"  {i:<4} {seg['start_ts']:<14} {seg['end_ts']:<14} {seg['duration_ts']:<12} {seg['type']}")


def _main():
    parser = argparse.ArgumentParser(
        description="Remove buffering segments from an OBS-recorded MP4",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python mp4_buffer_remover.py sansad_session.mp4
  python mp4_buffer_remover.py sansad_session.mp4 --spinner spinner.png
  python mp4_buffer_remover.py sansad_session.mp4 --threshold 8 --min-duration 0.8
  python mp4_buffer_remover.py sansad_session.mp4 --no-deleted --output my_output/
        """
    )
    parser.add_argument("input",              help="Path to input MP4 file")
    parser.add_argument("--spinner",          default=None,                         help="Path to spinner template PNG (optional but recommended)")
    parser.add_argument("--threshold",        type=int,   default=DEFAULTS["pixel_threshold"],   help=f"Pixel diff threshold (default: {DEFAULTS['pixel_threshold']})")
    parser.add_argument("--min-duration",     type=float, default=DEFAULTS["min_freeze_secs"],   help=f"Min buffering seconds to remove (default: {DEFAULTS['min_freeze_secs']})")
    parser.add_argument("--spinner-threshold",type=float, default=DEFAULTS["spinner_threshold"], help=f"Spinner match threshold 0-1 (default: {DEFAULTS['spinner_threshold']})")
    parser.add_argument("--sample-every",     type=int,   default=DEFAULTS["sample_every_n"],    help=f"Analyse every Nth frame (default: {DEFAULTS['sample_every_n']}, higher=faster)")
    parser.add_argument("--output",           default=None,                         help="Output folder path (default: auto-named next to input)")
    parser.add_argument("--no-deleted",       action="store_true",                  help="Skip creating the deleted_segments.mp4 file")
    parser.add_argument("--dry-run",          action="store_true",                  help="Detect only, don't cut video files")

    args = parser.parse_args()

    # ── Validate input ──────────────────────────────────────────────────────
    input_path = Path(args.input).resolve()
    if not input_path.exists():
        print(f"ERROR: File not found: {input_path}")
        sys.exit(1)
    if input_path.suffix.lower() not in (".mp4", ".mkv", ".mov", ".avi"):
        print(f"WARNING: Unexpected extension '{input_path.suffix}' — proceeding anyway")

    # ── Output folder ───────────────────────────────────────────────────────
    if args.output:
        output_dir = Path(args.output).resolve()
    else:
        output_dir = input_path.parent / f"{input_path.stem}_cleaned"
    output_dir.mkdir(parents=True, exist_ok=True)

    # ── Header ──────────────────────────────────────────────────────────────
    console.rule("[bold cyan]MP4 Buffer Remover[/bold cyan]" if RICH else "MP4 Buffer Remover")
    console.print(f"Input : {input_path}" if not RICH else f"  Input : [cyan]{input_path}[/cyan]")
    console.print(f"Output: {output_dir}"  if not RICH else f"  Output: [cyan]{output_dir}[/cyan]")
    console.print()

    # ── Load spinner template ───────────────────────────────────────────────
    spinner_tpl = load_spinner_template(args.spinner)

    # ── Phase 1: Detection ──────────────────────────────────────────────────
    console.rule("[bold]Phase 1: Detecting buffering[/bold]" if RICH else "Phase 1: Detecting buffering")
    with observe("video_cleaner.detect_buffering", input={"media_name": input_path.name}):
        buffer_segs, total_duration, fps, total_frames = detect_buffer_segments(
            str(input_path),
            pixel_threshold   = args.threshold,
            min_freeze_secs   = args.min_duration,
            spinner_template  = spinner_tpl,
            spinner_threshold = args.spinner_threshold,
            sample_every_n    = args.sample_every,
        )

    console.print(f"\n  Found [red]{len(buffer_segs)}[/red] buffering segment(s)" if RICH else f"\n  Found {len(buffer_segs)} buffering segment(s)")

    if not buffer_segs:
        console.print("[green]No buffering found! Video is clean.[/green]" if RICH else "No buffering found! Video is clean.")
        # Still write empty timings
        meta = {
            "source_file": str(input_path), "total_duration": total_duration,
            "fps": fps, "total_frames": total_frames,
            "pixel_threshold": args.threshold, "min_freeze_secs": args.min_duration,
            "spinner_template": args.spinner, "spinner_threshold": args.spinner_threshold,
            "sample_every_n": args.sample_every,
        }
        write_timings_json(str(output_dir), [], meta)
        write_timings_csv(str(output_dir), [])
        with observe("video_cleaner.publish_artifacts", metadata={"artifact_directory": output_dir.name}):
            storage_uri = publish_directory(output_dir)
        if storage_uri:
            console.print(f"Published artifacts: {storage_uri}")
        sys.exit(0)

    # ── Phase 2: Write timings ───────────────────────────────────────────────
    console.rule("[bold]Phase 2: Writing timings[/bold]" if RICH else "Phase 2: Writing timings")
    meta = {
        "source_file": str(input_path), "total_duration": total_duration,
        "fps": fps, "total_frames": total_frames,
        "pixel_threshold": args.threshold, "min_freeze_secs": args.min_duration,
        "spinner_template": args.spinner, "spinner_threshold": args.spinner_threshold,
        "sample_every_n": args.sample_every,
    }
    write_timings_json(str(output_dir), buffer_segs, meta)
    write_timings_csv(str(output_dir), buffer_segs)

    if args.dry_run:
        console.print("\n[yellow]Dry run — skipping video cutting.[/yellow]" if RICH else "\nDry run — skipping video cutting.")
        print_summary(buffer_segs, total_duration, str(output_dir))
        with observe("video_cleaner.publish_artifacts", metadata={"artifact_directory": output_dir.name}):
            storage_uri = publish_directory(output_dir)
        if storage_uri:
            console.print(f"Published artifacts: {storage_uri}")
        sys.exit(0)

    # ── Phase 3: Cut clean video ─────────────────────────────────────────────
    console.rule("[bold]Phase 3: Building clean_video.mp4[/bold]" if RICH else "Phase 3: Building clean_video.mp4")
    clean_segs = build_clean_segment_list(total_duration, buffer_segs)
    console.print(f"  Keeping {len(clean_segs)} clean segment(s)")
    with observe("video_cleaner.build_clean_video", metadata={"segment_count": len(clean_segs)}):
        ffmpeg_concat_segments(
            str(input_path), clean_segs,
            str(output_dir / "clean_video.mp4"),
            "clean_video"
        )

    # ── Phase 4: Cut deleted segments video ──────────────────────────────────
    if not args.no_deleted:
        console.rule("[bold]Phase 4: Building deleted_segments.mp4[/bold]" if RICH else "Phase 4: Building deleted_segments.mp4")
        with observe("video_cleaner.build_deleted_segments", metadata={"segment_count": len(buffer_segs)}):
            ffmpeg_concat_segments(
                str(input_path), buffer_segs,
                str(output_dir / "deleted_segments.mp4"),
                "deleted_segments"
            )

    # ── Summary ──────────────────────────────────────────────────────────────
    print_summary(buffer_segs, total_duration, str(output_dir))

    console.rule()
    console.print("[bold green]Done![/bold green]" if RICH else "Done!")
    console.print(f"\nOutput folder contents:")
    for f in sorted(output_dir.iterdir()):
        size = f.stat().st_size / (1024 * 1024)
        console.print(f"  {f.name:<30} {size:>7.1f} MB" if not RICH else f"  [cyan]{f.name:<30}[/cyan] {size:>7.1f} MB")

    with observe("video_cleaner.publish_artifacts", metadata={"artifact_directory": output_dir.name}):
        storage_uri = publish_directory(output_dir)
    if storage_uri:
        console.print(f"Published artifacts: {storage_uri}")


def main():
    media_name = Path(sys.argv[1]).name if len(sys.argv) > 1 else None
    try:
        with observe("video_cleaner.process", input={"media_name": media_name}):
            try:
                _main()
            except SystemExit as exc:
                if exc.code not in (None, 0):
                    raise
    finally:
        flush_telemetry()


if __name__ == "__main__":
    main()