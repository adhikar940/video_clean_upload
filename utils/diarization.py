import torch
from pyannote.audio import Pipeline
from pyannote.audio.pipelines.utils.hook import ProgressHook
import subprocess
import os
import argparse
from importlib import import_module
from pathlib import Path

try:
  import_module("dotenv").load_dotenv(Path(__file__).resolve().parent.parent / ".env", override=False)
except ImportError:
  pass

from ffmpeg_util import extract_audio

# (top-level execution moved into main to avoid running on import)

def run_diarization(video_path, token):
    """
    Run speaker diarization on video_path using the specified HuggingFace token.
    Returns the pyannote output object.
    """
    audio_file = extract_audio(video_path)

    # Check GPU availability
    if torch.cuda.is_available():
        device = torch.device("cuda")
        print("✅ GPU is available:", torch.cuda.get_device_name(0))
    else:
        device = torch.device("cpu")
        print("⚠️ GPU not available, using CPU")

    pipeline = Pipeline.from_pretrained(
        "pyannote/speaker-diarization-community-1",
        token=token
    )

    # Move pipeline to the selected device
    pipeline.to(device)

    with ProgressHook() as hook:
        output = pipeline(audio_file, hook=hook)

    return output

def print_results(output):
    for turn, speaker in output.speaker_diarization:
        print(f"start={turn.start:.1f}s stop={turn.end:.1f}s speaker_{speaker}")

if __name__ == "__main__":
    """
    Usage:
      python utils/diarization.py --video lok30.mkv
    The script looks for a Hugging Face token in this order:
      1) --token argument
      2) HUGGINGFACE_TOKEN environment variable
      3) HUGGINGFACE_ACCESS_TOKEN environment variable

    Example:
      python utils/diarization.py --video lok30.mkv --token YOUR_TOKEN_HERE

    Example output (what you'll see printed while the script runs):
      ✅ GPU is available: NVIDIA GeForce RTX 3080
      Running diarization on: lok30.mkv -> lok30.wav
      start=0.0s stop=4.5s speaker_0
      start=4.5s stop=9.2s speaker_1
      ...
    """
    # parser = argparse.ArgumentParser(description="Run speaker diarization on a video file.")
    # parser.add_argument("--video", required=True, help="Path to input video (e.g. lok30.mkv)")
    # parser.add_argument("--token", help="Hugging Face token (optional; otherwise read from env vars)")
    # args = parser.parse_args()

    token = os.environ.get("HUGGINGFACE_ACCESS_TOKEN") or os.environ.get("HUGGINGFACE_TOKEN")
    if not token:
        raise SystemExit("Missing Hugging Face token. Provide --token or set HUGGINGFACE_ACCESS_TOKEN env var.")

    # print(f"Running diarization on: {args.video}")
    # output = run_diarization(args.video, token)
    output = run_diarization("clips/lok30_00-00-00_00-01-30.mkv", token)
    print_results(output)
