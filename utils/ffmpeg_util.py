#!/usr/bin/env python3
"""
ffmpeg_utils.py

FFmpeg utility to:
1. Cut audio/video into multiple segments using timestamps
2. Merge multiple audio/video files into one
"""

import asyncio
import argparse
import concurrent.futures
import logging
import math
import os
import tempfile
from typing import Any, Coroutine, List, Optional, Sequence, Tuple, TypeVar, Union

logger = logging.getLogger(__name__)
_T = TypeVar("_T")


def run_async(coro: Coroutine[Any, Any, _T]) -> _T:
    """Execute an async coroutine from synchronous code, even inside a running loop."""
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return asyncio.run(coro)

    with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
        return pool.submit(asyncio.run, coro).result()


class FFmpegUtil:
    """Async wrapper for FFmpeg/FFprobe media cutting, trimming, merging, and audio extraction."""

    def __init__(self, ffmpeg_bin: str = "ffmpeg", ffprobe_bin: str = "ffprobe"):
        self.ffmpeg_bin = ffmpeg_bin
        self.ffprobe_bin = ffprobe_bin

    @staticmethod
    def safe_time(t: str) -> str:
        """Convert 00:01:30 -> 00-01-30."""
        return t.replace(":", "-")

    @staticmethod
    def parse_time_to_seconds(value: Optional[Union[str, int, float]]) -> Optional[float]:
        """Parse seconds or MM:SS / HH:MM:SS(.ms) timestamp into non-negative float seconds."""
        if value is None:
            return None
        if isinstance(value, bool):
            raise ValueError(f"Invalid time value: {value!r}")
        if isinstance(value, (int, float)):
            secs = float(value)
            if not math.isfinite(secs) or secs < 0:
                raise ValueError(f"Time must be a non-negative finite number, got: {value!r}")
            return secs

        raw = str(value).strip()
        if not raw:
            return None

        if ":" not in raw:
            try:
                secs = float(raw)
            except ValueError as exc:
                raise ValueError(
                    f"Invalid time format: {value!r}. Expected seconds, MM:SS, or HH:MM:SS."
                ) from exc
            if not math.isfinite(secs) or secs < 0:
                raise ValueError(f"Time must be non-negative, got: {value!r}")
            return secs

        parts = raw.split(":")
        if len(parts) not in (2, 3):
            raise ValueError(f"Invalid time format: {value!r}. Expected seconds, MM:SS, or HH:MM:SS.")

        try:
            if len(parts) == 2:
                hours = 0
                minutes = int(parts[0])
                seconds = float(parts[1])
            else:
                hours = int(parts[0])
                minutes = int(parts[1])
                seconds = float(parts[2])
        except ValueError as exc:
            raise ValueError(f"Invalid time format: {value!r}. Expected numeric components.") from exc

        if hours < 0 or minutes < 0 or minutes >= 60 or not math.isfinite(seconds) or seconds < 0 or seconds >= 60:
            raise ValueError(f"Time component out of range: {value!r}")

        return float(hours * 3600 + minutes * 60 + seconds)

    @staticmethod
    def format_seconds_tag(seconds: float) -> str:
        """Format seconds into a filesystem-safe tag (e.g. 90.0 -> '90s', 90.5 -> '90.5s')."""
        rounded = round(seconds, 3)
        if rounded.is_integer():
            return f"{int(rounded)}s"
        return f"{rounded:g}s"

    @classmethod
    def build_slice_tag(cls, start_sec: Optional[float], end_sec: Optional[float]) -> str:
        """Build a stable directory/filename tag for a [start_sec, end_sec] slice."""
        start_tag = cls.format_seconds_tag(start_sec or 0.0)
        end_tag = cls.format_seconds_tag(end_sec) if end_sec is not None else "end"
        return f"slice_{start_tag}_{end_tag}"

    async def run_cmd(self, cmd: Sequence[str]) -> str:
        """Execute an FFmpeg/FFprobe command asynchronously and return stdout."""
        cmd_list = [str(part) for part in cmd]
        logger.debug("▶ %s", " ".join(cmd_list))
        proc = await asyncio.create_subprocess_exec(
            *cmd_list,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
        stdout_bytes, stderr_bytes = await proc.communicate()
        stdout = stdout_bytes.decode("utf-8", errors="replace")
        stderr = stderr_bytes.decode("utf-8", errors="replace")
        if proc.returncode != 0:
            logger.error("FFmpeg command failed (exit %s): %s", proc.returncode, stderr.strip())
            raise RuntimeError(f"FFmpeg command failed (exit {proc.returncode}): {stderr.strip()}")
        return stdout

    async def probe_duration(self, media_path: str) -> Optional[float]:
        """Return media duration in seconds via ffprobe, or None if unavailable."""
        try:
            stdout = await self.run_cmd(
                [
                    self.ffprobe_bin,
                    "-v", "error",
                    "-show_entries", "format=duration",
                    "-of", "default=noprint_wrappers=1:nokey=1",
                    media_path,
                ]
            )
            dur = float(stdout.strip())
            return dur if math.isfinite(dur) and dur > 0 else None
        except Exception:
            return None

    async def extract_audio(self, video_path: str, audio_path: Optional[str] = None) -> str:
        """Extract 16kHz mono WAV audio from video_path if it does not already exist."""
        target_audio = audio_path or (video_path.rsplit(".", 1)[0] + ".wav")
        if not os.path.exists(target_audio):
            await self.run_cmd(
                [
                    self.ffmpeg_bin, "-y",
                    "-i", video_path,
                    "-vn",
                    "-ac", "1",
                    "-ar", "16000",
                    target_audio,
                ]
            )
        return target_audio

    async def trim_media(
        self,
        input_file: str,
        output_path: str,
        start_time: Optional[Union[str, int, float]] = None,
        end_time: Optional[Union[str, int, float]] = None,
        copy: bool = True,
    ) -> str:
        """Trim input_file to [start_time, end_time] and write to output_path."""
        start_sec = self.parse_time_to_seconds(start_time)
        end_sec = self.parse_time_to_seconds(end_time)
        if start_sec is not None and end_sec is not None and end_sec <= start_sec:
            raise ValueError(f"end_time ({end_time}) must be greater than start_time ({start_time}).")

        os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)

        cmd: List[str] = [self.ffmpeg_bin, "-y"]
        if start_sec is not None and start_sec > 0:
            cmd.extend(["-ss", f"{start_sec:.3f}"])
        cmd.extend(["-i", input_file])
        if end_sec is not None:
            duration_sec = end_sec - (start_sec or 0.0)
            cmd.extend(["-t", f"{duration_sec:.3f}"])
        if copy:
            cmd.extend(["-c", "copy", "-avoid_negative_ts", "make_zero"])
        cmd.append(output_path)

        await self.run_cmd(cmd)
        if not os.path.exists(output_path) or os.path.getsize(output_path) == 0:
            raise RuntimeError(f"FFmpeg trim produced an empty or missing file: {output_path}")
        return os.path.abspath(output_path)

    async def cut_media(
        self,
        input_file: str,
        segments: List[Tuple[str, str]],
        output_dir: str,
        prefix: Optional[str] = None,
    ) -> List[str]:
        """Cut input_file into multiple segment files inside output_dir."""
        os.makedirs(output_dir, exist_ok=True)
        base_name = os.path.splitext(os.path.basename(input_file))[0]
        ext = os.path.splitext(input_file)[1]
        outputs: List[str] = []

        for start, end in segments:
            start_s = self.safe_time(start)
            end_s = self.safe_time(end)
            filename = f"{prefix}_{start_s}_{end_s}{ext}" if prefix else f"{base_name}_{start_s}_{end_s}{ext}"
            output_path = os.path.join(output_dir, filename)
            cmd = [
                self.ffmpeg_bin,
                "-y",
                "-i", input_file,
                "-ss", start,
                "-to", end,
                "-c", "copy",
                output_path,
            ]
            await self.run_cmd(cmd)
            outputs.append(output_path)

        return outputs

    async def merge_media(self, input_files: List[str], output_file: str) -> str:
        """Concatenate multiple media files losslessly using FFmpeg concat demuxer."""
        with tempfile.NamedTemporaryFile(mode="w+", suffix=".txt", delete=False) as f:
            for file in input_files:
                f.write(f"file '{os.path.abspath(file)}'\n")
            list_file = f.name

        try:
            cmd = [
                self.ffmpeg_bin,
                "-y",
                "-f", "concat",
                "-safe", "0",
                "-i", list_file,
                "-c", "copy",
                output_file,
            ]
            await self.run_cmd(cmd)
        finally:
            if os.path.exists(list_file):
                os.remove(list_file)

        return output_file


_DEFAULT_FFMPEG = FFmpegUtil()


def extract_audio(video_path: str) -> str:
    return run_async(_DEFAULT_FFMPEG.extract_audio(video_path))


def run_cmd(cmd: Sequence[str]) -> str:
    return run_async(_DEFAULT_FFMPEG.run_cmd(cmd))


def safe_time(t: str) -> str:
    """Convert 00:01:30 -> 00-01-30"""
    return FFmpegUtil.safe_time(t)


# ---------------------------------------------------------
# CUT MEDIA
# ---------------------------------------------------------
def cut_media(
    input_file: str,
    segments: List[Tuple[str, str]],
    output_dir: str,
    prefix: str | None = None,
):
    return run_async(_DEFAULT_FFMPEG.cut_media(input_file, segments, output_dir, prefix=prefix))


# ---------------------------------------------------------
# MERGE MEDIA
# ---------------------------------------------------------
def merge_media(input_files: List[str], output_file: str):
    return run_async(_DEFAULT_FFMPEG.merge_media(input_files, output_file))


# ---------------------------------------------------------
# CLI
# ---------------------------------------------------------
def parse_segments(values: List[str]) -> List[Tuple[str, str]]:
    segments = []
    for v in values:
        if "-" not in v:
            raise ValueError(f"Invalid segment format: {v}")
        start, end = v.split("-", 1)
        segments.append((start, end))
    return segments


async def main():
    parser = argparse.ArgumentParser(
        description="""
FFmpeg Cut, Trim & Merge Utility

✔ Cut audio/video using timestamps
✔ Trim audio/video by optional start/end time
✔ Merge multiple audio/video files
✔ No re-encoding (fast, lossless)
✔ Works for MP4, MKV, MP3, WAV, etc.
""",
        formatter_class=argparse.RawTextHelpFormatter,
        epilog="""
========================
GLOBAL EXAMPLES
========================

1) Cut video into multiple clips (no prefix)
-------------------------------------------
python utils/ffmpeg_util.py cut \\
  --input input.mp4 \\
  --segments 00:00:00-00:01:30 00:01:30-00:03:00

Output files:
  output/input_00-00-00_00-01-30.mp4
  output/input_00-01-30_00-03-00.mp4


2) Cut audio with prefix
------------------------
python utils/ffmpeg_util.py cut \\
  --input speech.wav \\
  --segments 00:00:00-00:00:45 \\
  --prefix intro

Output file:
  output/intro_00-00-00_00-00-45.wav


3) Trim a single time range
---------------------------
python utils/ffmpeg_util.py trim \\
  --input input.mp4 \\
  --output clips/trimmed.mp4 \\
  --start-time 00:01:00 \\
  --end-time 00:03:00


4) Merge multiple video files
-----------------------------
python utils/ffmpeg_util.py merge \\
  --inputs clip_1.mp4 clip_2.mp4 clip_3.mp4 \\
  --output final.mp4

Output:
  final.mp4

========================
NOTES
========================
- All merge inputs must have same codec/format
- Timestamps format: HH:MM:SS (or seconds / MM:SS for trim)
- ':' is auto-replaced with '-' in filenames
- Uses ffmpeg -c copy (no re-encoding)
""",
    )

    sub = parser.add_subparsers(dest="cmd", required=True)

    # CUT
    cut = sub.add_parser(
        "cut",
        help="Cut audio/video by timestamps",
        formatter_class=argparse.RawTextHelpFormatter,
        epilog="""
CUT COMMAND EXAMPLES
--------------------

Without prefix:
python utils/ffmpeg_util.py cut \\
  --input video.mp4 \\
  --segments 00:00:00-00:01:00

Creates:
  output/video_00-00-00_00-01-00.mp4


With prefix:
python utils/ffmpeg_util.py cut \\
  --input video.mp4 \\
  --segments 00:01:00-00:02:00 \\
  --prefix clip

Creates:
  output/clip_00-01-00_00-02-00.mp4
""",
    )

    cut.add_argument("--input", required=True, help="Input audio/video file")
    cut.add_argument(
        "--segments",
        required=True,
        nargs="+",
        help="Segments like: 00:00:00-00:01:00 00:01:00-00:02:30",
    )
    cut.add_argument("--outdir", default="output", help="Output directory (default: output)")
    cut.add_argument("--prefix", default=None, help="Optional filename prefix")

    # TRIM
    trim = sub.add_parser(
        "trim",
        help="Trim audio/video by optional start/end time",
    )
    trim.add_argument("--input", required=True, help="Input audio/video file")
    trim.add_argument("--output", required=True, help="Trimmed output file path")
    trim.add_argument("--start-time", "--start_time", dest="start_time", default=None, help="Start time (sec, MM:SS, HH:MM:SS)")
    trim.add_argument("--end-time", "--end_time", dest="end_time", default=None, help="End time (sec, MM:SS, HH:MM:SS)")

    # MERGE
    merge = sub.add_parser(
        "merge",
        help="Merge audio/video files",
        formatter_class=argparse.RawTextHelpFormatter,
        epilog="""
MERGE COMMAND EXAMPLE
--------------------

python utils/ffmpeg_util.py merge \\
  --inputs part1.mp4 part2.mp4 part3.mp4 \\
  --output merged.mp4
""",
    )

    merge.add_argument("--inputs", nargs="+", required=True, help="Input files to merge")
    merge.add_argument("--output", required=True, help="Merged output file")

    args = parser.parse_args()
    ffmpeg = FFmpegUtil()

    if args.cmd == "cut":
        segs = parse_segments(args.segments)
        files = await ffmpeg.cut_media(
            input_file=args.input,
            segments=segs,
            output_dir=args.outdir,
            prefix=args.prefix,
        )
        print("\n✅ Created files:")
        for f in files:
            print(" ", f)

    elif args.cmd == "trim":
        out = await ffmpeg.trim_media(
            input_file=args.input,
            output_path=args.output,
            start_time=args.start_time,
            end_time=args.end_time,
        )
        print("\n✅ Trimmed file:", out)

    elif args.cmd == "merge":
        out = await ffmpeg.merge_media(args.inputs, args.output)
        print("\n✅ Merged file:", out)


async def _example():
    ffmpeg = FFmpegUtil()
    segments = [
        ("01:29:45", "01:35:41"),
    ]

    outputs = await ffmpeg.cut_media(
        input_file="/home/mohan/2026-08-12 09-33-54.mkv",
        segments=segments,
        output_dir="clips",
        prefix=None,  # or omit
    )
    return outputs


if __name__ == "__main__":
    # asyncio.run(main())
    asyncio.run(_example())
