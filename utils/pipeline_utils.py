"""
pipeline_utils.py

Utility that takes a video file, performs (best-effort) speaker segmentation + language detection,
translates each speaker's segments into Hindi, English and Telugu, and synthesizes audio files for
each target language using the speaker's voice where possible.

Notes / limitations:
- This is a prototype and uses a series of fallbacks. True high-quality voice cloning requires
  large models and GPU (for example: Resemblyzer + Coqui TTS multi-speaker models / VITS / XTTS-v2).
- The script tries to use Coqui TTS (package `TTS`) for voice cloning if available and a compatible
  multi-speaker model is installed. If not available, it falls back to `pyttsx3` (no cloning).
- For transcription it uses OpenAI's `whisper` package (small/medium recommended). For translation
  it uses `googletrans` (unofficial Google Translate API) for simplicity. You can replace
  translations with an offline M2M/NLLB model if you prefer (requires large downloads).

Behaviour:
- Input: path to video file.
- Output: three audio files placed next to the video named: <video_basename>_hi.wav, _en.wav, _te.wav
- Returns a dict summarizing generated files and segments.

Usage example:
>>> from utils.pipeline_utils import process_video_to_multilang_audio
>>> res = process_video_to_multilang_audio('/data/input.mp4')
>>> print(res)

"""
import os
import subprocess
import tempfile
from pathlib import Path
from typing import List, Dict

try:
    import whisper
except Exception:
    whisper = None

try:
    from pydub import AudioSegment, silence
except Exception:
    AudioSegment = None
    silence = None

try:
    from googletrans import Translator
except Exception:
    Translator = None

try:
    from TTS.api import TTS
except Exception:
    TTS = None

try:
    import pyttsx3
except Exception:
    pyttsx3 = None


TARGET_LANGS = {
    'hi': 'hindi',
    'en': 'english',
    'te': 'telugu'
}


def extract_audio(video_path: str, out_audio: str) -> None:
    """Extracts audio from video using ffmpeg into WAV (16k mono recommended).
    """
    cmd = [
        'ffmpeg', '-y', '-i', str(video_path),
        '-ac', '1', '-ar', '16000', str(out_audio)
    ]
    proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    if proc.returncode != 0:
        raise RuntimeError(f"ffmpeg audio extraction failed: {proc.stderr.decode()}")


def simple_speech_segments(audio_path: str, min_silence_len=700, silence_thresh=-40) -> List[Dict]:
    """Return list of segments (start_ms, end_ms) by detecting non-silent ranges.
    Falls back to a single full-audio segment if pydub is not available.
    """
    if AudioSegment is None or silence is None:
        return [{'start': 0.0, 'end': None}]

    audio = AudioSegment.from_wav(audio_path)
    nonsilent = silence.detect_nonsilent(audio, min_silence_len=min_silence_len, silence_thresh=silence_thresh)
    segments = []
    for s in nonsilent:
        start_ms, end_ms = s
        segments.append({'start': start_ms / 1000.0, 'end': end_ms / 1000.0})
    if not segments:
        return [{'start': 0.0, 'end': len(audio) / 1000.0}]
    return segments


def transcribe_segment_with_whisper(model, audio_path: str, start: float, end: float) -> Dict:
    """Transcribe a short segment using whisper model. Returns {text, language}.
    If whisper is not available, raises.
    """
    if whisper is None:
        raise RuntimeError('whisper package is required for transcription')

    # Create a temp clip for the segment and return transcript + clip path
    with tempfile.NamedTemporaryFile(suffix='.wav', delete=False) as tmp:
        clip_path = tmp.name
    # extract segment using ffmpeg
    cmd = [
        'ffmpeg', '-y', '-i', audio_path,
        '-ss', str(start), '-to', str(end), '-ac', '1', '-ar', '16000', clip_path
    ]
    proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    if proc.returncode != 0:
        if os.path.exists(clip_path):
            os.remove(clip_path)
        raise RuntimeError('ffmpeg failed to trim segment: ' + proc.stderr.decode())

    result = model.transcribe(clip_path)
    text = result.get('text', '').strip()
    lang = result.get('language', None)
    return {'text': text, 'language': lang, 'clip_path': clip_path}


def translate_text(text: str, dest: str = 'en') -> str:
    if Translator is None:
        # Fallback: if no translator available, return original text
        return text
    translator = Translator()
    res = translator.translate(text, dest=dest)
    return res.text


def synthesize_tts(text: str, out_path: str, speaker_wav: str = None, lang: str = 'en') -> None:
    """Try to synthesize text using Coqui TTS with speaker cloning if possible; fallback to pyttsx3.
    """
    if TTS is not None:
        try:
            # Try a small multilingual model that supports speaker_wav if available on the system.
            # Model name may need to be adapted by the user. This is a best-effort call.
            tts = TTS(list(TTS.list_models())[0])
            tts.tts_to_file(text=text, speaker_wav=speaker_wav, file_path=out_path)
            return
        except Exception:
            pass

    if pyttsx3 is not None:
        engine = pyttsx3.init()
        engine.save_to_file(text, out_path)
        engine.runAndWait()
        return

    # If no TTS available, write an empty file as placeholder
    Path(out_path).write_bytes(b'')


def concat_audio_files(file_list: List[str], out_path: str) -> None:
    """Concatenate WAV files into a single WAV output. Uses pydub if available, else ffmpeg concat.
    """
    if not file_list:
        Path(out_path).write_bytes(b'')
        return

    if AudioSegment is not None:
        combined = None
        for f in file_list:
            seg = AudioSegment.from_wav(f)
            if combined is None:
                combined = seg
            else:
                combined += seg
        combined.export(out_path, format='wav')
        return

    # ffmpeg concat fallback: create a temporary file list
    with tempfile.NamedTemporaryFile(mode='w', delete=False, suffix='.txt') as lf:
        for f in file_list:
            lf.write(f"file '{os.path.abspath(f)}'\n")
        list_path = lf.name
    cmd = ['ffmpeg', '-y', '-f', 'concat', '-safe', '0', '-i', list_path, '-c', 'copy', out_path]
    proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    os.remove(list_path)
    if proc.returncode != 0:
        raise RuntimeError('ffmpeg concat failed: ' + proc.stderr.decode())


def process_video_to_multilang_audio(video_path: str) -> Dict:
    """
    Main entry point.

    Steps:
    1. Extract audio to WAV
    2. Detect non-silent segments (simple speaker turn proxy)
    3. Transcribe each segment with whisper
    4. Detect language per segment (from whisper result)
    5. For each language block, translate text into hi/en/te
    6. Synthesize per-language audio, attempting to clone speaker voice (best-effort)

    Returns summary dict with paths to generated files.
    """
    video_path = Path(video_path)
    if not video_path.exists():
        raise FileNotFoundError(video_path)

    base = video_path.with_suffix('')
    tmp_dir = Path(tempfile.mkdtemp(prefix='pipeline_'))
    wav = str(tmp_dir / (base.name + '.wav'))
    extract_audio(str(video_path), wav)

    # simple segmentation
    segments = simple_speech_segments(wav)

    # load whisper model if available
    whisper_model = None
    if whisper is not None:
        whisper_model = whisper.load_model('small')

    per_segment = []
    for idx, seg in enumerate(segments):
        start = seg['start']
        end = seg['end']
        if whisper_model is not None:
            try:
                t = transcribe_segment_with_whisper(whisper_model, wav, start, end)
                clip_path = t.get('clip_path')
            except Exception as e:
                t = {'text': '', 'language': None, 'clip_path': None}
                clip_path = None
        else:
            t = {'text': '', 'language': None, 'clip_path': None}
            clip_path = None
        per_segment.append({'start': start, 'end': end, 'text': t['text'], 'language': t['language'], 'clip_path': clip_path})

    # For each segment, translate and synthesize per target language, then concatenate per-language
    lang_segment_files = {code: [] for code in TARGET_LANGS.keys()}
    translations = {code: [] for code in TARGET_LANGS.keys()}

    for i, seg in enumerate(per_segment):
        text = seg['text']
        clip = seg.get('clip_path')
        # skip empty text segments
        if not text:
            # still create short silent placeholders to maintain timing if desired
            continue
        for code in TARGET_LANGS.keys():
            try:
                translated = translate_text(text, dest=code if code != 'hi' else 'hi')
            except Exception:
                translated = text
            translations[code].append(translated)
            # create a per-segment TTS output
            seg_out = str(tmp_dir / f"seg_{i}_{code}.wav")
            try:
                synthesize_tts(translated, seg_out, speaker_wav=clip, lang=code)
            except Exception:
                # fallback: write placeholder empty file
                Path(seg_out).write_bytes(b'')
            lang_segment_files[code].append(seg_out)

    out_files = {}
    # concatenate per-language segment files
    for code in TARGET_LANGS.keys():
        final_out = str(video_path.parent / f"{video_path.stem}_{code}.wav")
        concat_audio_files(lang_segment_files[code], final_out)
        out_files[code] = final_out

    return {
        'video': str(video_path),
        'segments': per_segment,
        'translations': translations,
        'audio_files': out_files,
        'tmp_dir': str(tmp_dir)
    }


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('video', help='Path to video file')
    args = parser.parse_args()
    res = process_video_to_multilang_audio(args.video)
    print('Result:')
    print(res)
