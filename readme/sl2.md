# SL2 — Usage

Basic usage:

- Input: path to a video file (local).
- Output: three concatenated WAV files (Hindi, English, Telugu) placed next to the source video.

Command:

```bash
python utils/pipeline_utils.py /path/to/video.mp4
```

Optional flags (if implemented in script):
- --out-dir /path/to/output   # where to write final files
- --keep-temp                 # keep per-segment temp files for debugging
- --langs en,hi,te            # override target languages

Generated files (example):
- video_en.wav
- video_hi.wav
- video_te.wav