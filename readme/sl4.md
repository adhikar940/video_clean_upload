# SL4 — Notes & Limitations

- ffmpeg is required and must be on PATH.
- Transcription: script uses Whisper if installed; fallback behavior may produce empty transcripts.
- Translation: uses googletrans (unofficial, online). Network required. For offline translation use M2M/NLLB (large models).
- Voice cloning: best-effort via Coqui TTS (if installed and model supports reference cloning). If not available, falls back to system TTS (no cloning).
- Speaker diarization: current pipeline uses non-silent segment detection as a proxy. For accurate multi-speaker clustering use pyannote/respeaker + embedding clustering.
- Large-model options (offline translation, high-quality cloning) need substantial RAM/GPU and model downloads.
- Temporary files: per-segment clips are stored in a temp directory (can be removed with --keep-temp flag behavior reversed).
- If you want deterministic same-speaker voice across non-contiguous segments, add embedding extraction + clustering (can be implemented next).
```// filepath: /media/mohan/mn/adhikar/adhikar-docker-compose/video_clean_upload/readme/sl4.md

# SL4 — Notes & Limitations

- ffmpeg is required and must be on PATH.
- Transcription: script uses Whisper if installed; fallback behavior may produce empty transcripts.
- Translation: uses googletrans (unofficial, online). Network required. For offline translation use M2M/NLLB (large models).
- Voice cloning: best-effort via Coqui TTS (if installed and model supports reference cloning). If not available, falls back to system TTS (no cloning).
- Speaker diarization: current pipeline uses non-silent segment detection as a proxy. For accurate multi-speaker clustering use pyannote/respeaker + embedding clustering.
- Large-model options (offline translation, high-quality cloning) need substantial RAM/GPU and model downloads.
- Temporary files: per-segment clips are stored in a temp directory (can be removed with --keep-temp flag behavior reversed).
- If you want deterministic same-speaker voice across non-contiguous segments, add embedding extraction + clustering (can be implemented next).