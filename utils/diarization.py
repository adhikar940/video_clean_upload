from pyannote.audio import Pipeline

# load pretrained pipeline (community model)
pipeline = Pipeline.from_pretrained(
    "pyannote/speaker-diarization-community-1",
    token="YOUR_HF_TOKEN"
)

# run diarization on a file
diarization = pipeline("my_audio.wav")

# print segments
for turn, speaker in diarization.speaker_diarization:
    print(f"{speaker}: {turn.start:.2f}-{turn.end:.2f}s")
