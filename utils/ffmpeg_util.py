#!/usr/bin/env python3
"""
ffmpeg_utils.py

FFmpeg utility to:
1. Cut audio/video into multiple segments using timestamps
2. Merge multiple audio/video files into one
"""

import subprocess
import argparse
import os
import tempfile
from typing import List, Tuple

def extract_audio(video_path):
    audio_path = video_path.rsplit(".", 1)[0] + ".wav"
    if not os.path.exists(audio_path):
        subprocess.run([
            "ffmpeg", "-y",
            "-i", video_path,
            "-vn",
            "-ac", "1",
            "-ar", "16000",
            audio_path
        ], check=True)
    return audio_path


def run_cmd(cmd):
    print("▶", " ".join(cmd))
    result = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    if result.returncode != 0:
        print(result.stderr)
        raise RuntimeError("FFmpeg command failed")


def safe_time(t: str) -> str:
    """Convert 00:01:30 -> 00-01-30"""
    return t.replace(":", "-")


# ---------------------------------------------------------
# CUT MEDIA
# ---------------------------------------------------------
def cut_media(
    input_file: str,
    segments: List[Tuple[str, str]],
    output_dir: str,
    prefix: str | None = None,
):
    os.makedirs(output_dir, exist_ok=True)

    base_name = os.path.splitext(os.path.basename(input_file))[0]
    ext = os.path.splitext(input_file)[1]

    outputs = []

    for start, end in segments:
        start_s = safe_time(start)
        end_s = safe_time(end)

        if prefix:
            filename = f"{prefix}_{start_s}_{end_s}{ext}"
        else:
            filename = f"{base_name}_{start_s}_{end_s}{ext}"

        output_path = os.path.join(output_dir, filename)

        cmd = [
            "ffmpeg",
            "-y",
            "-i", input_file,
            "-ss", start,
            "-to", end,
            "-c", "copy",
            output_path,
        ]

        run_cmd(cmd)
        outputs.append(output_path)

    return outputs


# ---------------------------------------------------------
# MERGE MEDIA
# ---------------------------------------------------------
def merge_media(input_files: List[str], output_file: str):
    with tempfile.NamedTemporaryFile(mode="w+", suffix=".txt", delete=False) as f:
        for file in input_files:
            f.write(f"file '{os.path.abspath(file)}'\n")
        list_file = f.name

    try:
        cmd = [
            "ffmpeg",
            "-y",
            "-f", "concat",
            "-safe", "0",
            "-i", list_file,
            "-c", "copy",
            output_file,
        ]
        run_cmd(cmd)
    finally:
        os.remove(list_file)

    return output_file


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


def main():
    parser = argparse.ArgumentParser(
        description="""
FFmpeg Cut & Merge Utility

✔ Cut audio/video using timestamps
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
python ffmpeg_utils.py cut \\
  --input input.mp4 \\
  --segments 00:00:00-00:01:30 00:01:30-00:03:00

Output files:
  output/input_00-00-00_00-01-30.mp4
  output/input_00-01-30_00-03-00.mp4


2) Cut audio with prefix
------------------------
python ffmpeg_utils.py cut \\
  --input speech.wav \\
  --segments 00:00:00-00:00:45 \\
  --prefix intro

Output file:
  output/intro_00-00-00_00-00-45.wav


3) Merge multiple video files
-----------------------------
python ffmpeg_utils.py merge \\
  --inputs clip_1.mp4 clip_2.mp4 clip_3.mp4 \\
  --output final.mp4

Output:
  final.mp4

========================
NOTES
========================
- All merge inputs must have same codec/format
- Timestamps format: HH:MM:SS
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
python ffmpeg_utils.py cut \\
  --input video.mp4 \\
  --segments 00:00:00-00:01:00

Creates:
  output/video_00-00-00_00-01-00.mp4


With prefix:
python ffmpeg_utils.py cut \\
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

    # MERGE
    merge = sub.add_parser(
        "merge",
        help="Merge audio/video files",
        formatter_class=argparse.RawTextHelpFormatter,
        epilog="""
MERGE COMMAND EXAMPLE
--------------------

python ffmpeg_utils.py merge \\
  --inputs part1.mp4 part2.mp4 part3.mp4 \\
  --output merged.mp4
""",
    )

    merge.add_argument("--inputs", nargs="+", required=True, help="Input files to merge")
    merge.add_argument("--output", required=True, help="Merged output file")

    args = parser.parse_args()

    if args.cmd == "cut":
        segs = parse_segments(args.segments)
        files = cut_media(
            input_file=args.input,
            segments=segs,
            output_dir=args.outdir,
            prefix=args.prefix,
        )
        print("\n✅ Created files:")
        for f in files:
            print(" ", f)

    elif args.cmd == "merge":
        out = merge_media(args.inputs, args.output)
        print("\n✅ Merged file:", out)


if __name__ == "__main__":
    #main()
    segments = [
    ("02:05:00", "02:25:00")
    ]

    outputs = cut_media(
        input_file="/home/mohan/obsrecordings/2026-03-24 09-59-03.mp4",
        segments=segments,
        output_dir="clips",
        prefix=None,   # or omit
    )
