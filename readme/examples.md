# SL3 — Examples

1) Run on sample video:

```bash
python utils/pipeline_utils.py samples/meeting.mp4
```

Expected console output (summary):

- Extracted audio → samples/meeting_audio.wav  
- Detected N speech segments  
- Transcribed segments with Whisper  
- Translated segments to: hi, en, te  
- Synthesized per-language audio and concatenated:
  - samples/meeting_hi.wav
  - samples/meeting_en.wav
  - samples/meeting_te.wav

2) Minimal example (single short clip):

```bash
python utils/pipeline_utils.py samples/short_clip.mp4 --keep-temp
```

Check temp/ for per-segment WAVs and debug logs.