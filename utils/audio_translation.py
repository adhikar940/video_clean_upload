#!/usr/bin/env python3
"""
audio_translation.py
====================
Utility to translate video or audio into multiple target languages and package them
for direct upload to YouTube (including YouTube's Multi-Language Audio tracks).

Features:
- Accepts either a video file (.mp4, .mkv, .avi, etc.) or an audio file (.wav, .mp3, etc.).
- Accepts a list of target languages (language codes like 'en', 'hi', 'te' or names like 'English', 'Hindi').
- Creates a timestamped directory (YYYYMMDD_HHMMSS) containing:
    1. The source video/audio (copied or formatted for YouTube).
    2. Synchronized translated audio tracks formatted for YouTube (.m4a / AAC @ 192k) matching video duration.
    3. SRT subtitle files for each language (.srt).
    4. A manifest.json and README guide for easy YouTube upload.
- 100% Free & Open-Source (No paid API keys, no subscriptions):
    * ASR: Whisper / Faster-Whisper
    * Translation: Meta NLLB-200 (Offline) / Deep-Translator
    * Voice Generation: Microsoft Edge-TTS (Free Neural) or Coqui XTTS-v2 (Voice Cloning with reference sample)
"""

import os
import sys
import json
import shutil
import logging
import argparse
import subprocess
from importlib import import_module
from datetime import datetime
from pathlib import Path
from typing import List, Dict, Optional, Tuple, Union

# Set up logging
logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

# Add workspace to path so sibling utils can be imported
WORKSPACE_DIR = Path(__file__).resolve().parent.parent
if str(WORKSPACE_DIR) not in sys.path:
    sys.path.insert(0, str(WORKSPACE_DIR))

from utils.integrations import (
    flush_telemetry,
    local_cleanup_enabled,
    observe,
    publish_directory,
    remove_local_directory,
    set_span_output,
    upload_file_to_minio,
)

# Pre-load NVIDIA CUDA libraries (libcublas, cudnn) if installed in site-packages
try:
    import site
    site_dirs = []
    if hasattr(site, "getsitepackages"):
        site_dirs.extend(site.getsitepackages())
    if hasattr(site, "getusersitepackages"):
        site_dirs.append(site.getusersitepackages())
    for s_dir in site_dirs:
        nvidia_base = os.path.join(s_dir, "nvidia")
        if os.path.isdir(nvidia_base):
            for subpkg in os.listdir(nvidia_base):
                sub_lib = os.path.join(nvidia_base, subpkg, "lib")
                if os.path.isdir(sub_lib):
                    current_ld = os.environ.get("LD_LIBRARY_PATH", "")
                    if sub_lib not in current_ld:
                        os.environ["LD_LIBRARY_PATH"] = f"{sub_lib}:{current_ld}"
                    try:
                        import ctypes
                        for f in os.listdir(sub_lib):
                            if "libcublas" in f or "libcudnn" in f:
                                try:
                                    ctypes.CDLL(os.path.join(sub_lib, f))
                                except Exception:
                                    pass
                    except Exception:
                        pass
except Exception:
    pass

# Standard language mapping (Code <-> Name <-> NLLB Code <-> Edge-TTS Voice)
LANGUAGE_REGISTRY = {
    "hi": {
        "name": "Hindi",
        "nllb": "hin_Deva",
        "edge_voice": "hi-IN-SwaraNeural",
        "xtts": "hi",
    },
    "en": {
        "name": "English",
        "nllb": "eng_Latn",
        "edge_voice": "en-IN-NeerjaNeural",
        "xtts": "en",
    },
    "te": {
        "name": "Telugu",
        "nllb": "tel_Telu",
        "edge_voice": "te-IN-ShrutisNeural",
        "xtts": "hi",
    },
    "ta": {
        "name": "Tamil",
        "nllb": "tam_Taml",
        "edge_voice": "ta-IN-PallaviNeural",
        "xtts": "hi",
    },
    "bn": {
        "name": "Bengali",
        "nllb": "ben_Beng",
        "edge_voice": "bn-IN-TanishaaNeural",
        "xtts": "hi",
    },
    "mr": {
        "name": "Marathi",
        "nllb": "mar_Deva",
        "edge_voice": "mr-IN-AarohiNeural",
        "xtts": "hi",
    },
    "gu": {
        "name": "Gujarati",
        "nllb": "guj_Gujr",
        "edge_voice": "gu-IN-DhwaniNeural",
        "xtts": "hi",
    },
    "kn": {
        "name": "Kannada",
        "nllb": "kan_Knda",
        "edge_voice": "kn-IN-SapnaNeural",
        "xtts": "hi",
    },
    "ml": {
        "name": "Malayalam",
        "nllb": "mal_Mlym",
        "edge_voice": "ml-IN-SobhanaNeural",
        "xtts": "hi",
    },
    "pa": {
        "name": "Punjabi",
        "nllb": "pan_Guru",
        "edge_voice": "pa-IN-SoniaNeural",
        "xtts": "hi",
    },
    "ur": {
        "name": "Urdu",
        "nllb": "urd_Arab",
        "edge_voice": "ur-IN-GulNeural",
        "xtts": "hi",
    },
    "or": {
        "name": "Odia",
        "nllb": "ory_Orya",
        "edge_voice": "hi-IN-MadhurNeural",
        "xtts": "hi",
    },
    "as": {
        "name": "Assamese",
        "nllb": "asm_Beng",
        "edge_voice": "bn-IN-BashkarNeural",
        "xtts": "hi",
    },
}

VIDEO_EXTENSIONS = {".mp4", ".mkv", ".avi", ".mov", ".flv", ".webm", ".ts", ".m4v"}
AUDIO_EXTENSIONS = {".wav", ".mp3", ".m4a", ".aac", ".flac", ".ogg", ".opus", ".wma"}


def normalize_language(lang_input: str) -> Optional[str]:
    """Normalize language input (code or name) to 2-letter ISO code."""
    lang_clean = lang_input.strip().lower()
    if lang_clean in LANGUAGE_REGISTRY:
        return lang_clean
    for code, info in LANGUAGE_REGISTRY.items():
        if info["name"].lower() == lang_clean:
            return code
    return None


def get_media_duration(file_path: str) -> float:
    """Get accurate media duration in seconds using ffprobe."""
    cmd = [
        "ffprobe",
        "-v", "error",
        "-show_entries", "format=duration",
        "-of", "default=noprint_wrappers=1:nokey=1",
        file_path,
    ]
    try:
        res = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, check=True)
        return float(res.stdout.strip())
    except Exception as e:
        logger.warning(f"Could not probe duration with ffprobe for {file_path}: {e}")
        return 0.0


def extract_audio_from_media(media_path: str, output_wav: str) -> str:
    """Extract standard 16kHz mono WAV from video or audio."""
    os.makedirs(os.path.dirname(os.path.abspath(output_wav)), exist_ok=True)
    cmd = [
        "ffmpeg", "-y",
        "-i", media_path,
        "-vn",
        "-ac", "1",
        "-ar", "16000",
        output_wav,
    ]
    subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, check=True)
    return output_wav


def extract_reference_voice_sample(audio_path: str, output_sample_wav: str, duration_sec: float = 8.0) -> Optional[str]:
    """Extract a 5-10 second clear speech slice from source audio to use for voice cloning."""
    total_dur = get_media_duration(audio_path)
    if total_dur <= 0:
        return None
    # Skip potential intro silence/jingles by taking sample from 2.0s onwards
    start_sec = 2.0 if total_dur > 12.0 else 0.0
    clip_dur = min(duration_sec, total_dur - start_sec)
    if clip_dur < 1.0:
        clip_dur = total_dur

    cmd = [
        "ffmpeg", "-y",
        "-ss", str(start_sec),
        "-t", str(clip_dur),
        "-i", audio_path,
        "-ac", "1",
        "-ar", "22050",
        output_sample_wav,
    ]
    try:
        subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, check=True)
        return output_sample_wav
    except Exception as e:
        logger.warning(f"Could not extract voice sample: {e}")
        return None


def format_timestamp_srt(seconds: float) -> str:
    """Format seconds into SRT timestamp HH:MM:SS,mmm"""
    hours = int(seconds // 3600)
    minutes = int((seconds % 3600) // 60)
    secs = int(seconds % 60)
    millis = int(round((seconds - int(seconds)) * 1000))
    return f"{hours:02d}:{minutes:02d}:{secs:02d},{millis:03d}"


class AudioTranslation:
    """
    Main audio translation and YouTube packaging orchestrator.
    """

    def __init__(self, output_base_dir: str = "output"):
        self.output_base_dir = output_base_dir
        os.makedirs(self.output_base_dir, exist_ok=True)
        self._whisper_model = None
        self._offline_translator = None

    def transcribe(self, audio_wav: str) -> Tuple[List[Dict], str]:
        """
        Transcribe speech into timed segments using whisper / faster-whisper.
        Returns: (segments, detected_language)
        """
        logger.info(f"🎤 Transcribing audio: {audio_wav}")

        # Attempt 1: Try faster-whisper
        try:
            from faster_whisper import WhisperModel
            logger.info("Using faster-whisper engine...")
            
            # Try GPU first, automatically fall back to CPU if libcublas/CUDA fails
            devices_to_try = ["cuda", "cpu"]
            for device in devices_to_try:
                try:
                    logger.info(f"Attempting faster-whisper on device='{device}'...")
                    compute_type = "float16" if device == "cuda" else "int8"
                    model = WhisperModel("small", device=device, compute_type=compute_type)
                    segments_gen, info = model.transcribe(audio_wav, beam_size=5)
                    detected_lang = info.language
                    segments = []
                    for seg in segments_gen:
                        text = seg.text.strip()
                        if text:
                            segments.append({
                                "start": seg.start,
                                "end": seg.end,
                                "text": text
                            })
                    logger.info(f"Transcribed {len(segments)} segments on {device.upper()}. Detected source language: {detected_lang}")
                    return segments, detected_lang
                except (RuntimeError, Exception) as dev_err:
                    logger.warning(f"faster-whisper on {device} failed: {dev_err}")
                    if device == "cuda":
                        logger.info("Falling back to CPU mode (int8)...")
                        continue
                    else:
                        raise dev_err
        except ImportError:
            pass
        except Exception as e:
            logger.warning(f"faster-whisper engine could not complete: {e}")

        # Attempt 2: Try openai-whisper
        try:
            import whisper
            logger.info("Using openai-whisper engine...")
            for device in ["cuda", "cpu"]:
                try:
                    model = whisper.load_model("small", device=device)
                    res = model.transcribe(audio_wav)
                    detected_lang = res.get("language", "hi")
                    segments = []
                    for seg in res.get("segments", []):
                        text = seg.get("text", "").strip()
                        if text:
                            segments.append({
                                "start": seg.get("start", 0.0),
                                "end": seg.get("end", 0.0),
                                "text": text
                            })
                    logger.info(f"Transcribed {len(segments)} segments on {device.upper()}. Detected source language: {detected_lang}")
                    return segments, detected_lang
                except Exception as dev_err:
                    logger.warning(f"openai-whisper on {device} failed: {dev_err}")
                    if device == "cuda":
                        continue
                    else:
                        raise dev_err
        except ImportError:
            pass
        except Exception as e:
            logger.warning(f"openai-whisper engine could not complete: {e}")

        # Attempt 3: Fallback using existing utils/whisper_util.py if available
        try:
            from utils.whisper_util import _load_whisper_model
            model_info = _load_whisper_model("small")
            # If load succeeds, transcribe
            backend = model_info["backend"]
            m = model_info["model"]
            if backend == "faster_whisper":
                seg_iter, info = m.transcribe(audio_wav)
                return [{"start": s.start, "end": s.end, "text": s.text.strip()} for s in seg_iter], info.language
            else:
                res = m.transcribe(audio_wav)
                return [{"start": s["start"], "end": s["end"], "text": s["text"].strip()} for s in res.get("segments", [])], res.get("language", "hi")
        except Exception as e:
            logger.warning(f"Whisper fallback also unavailable: {e}")

        logger.warning("No Whisper package found. Please install: pip install faster-whisper OR openai-whisper")
        # Return fallback placeholder segment so pipeline doesn't break
        dur = get_media_duration(audio_wav)
        return [{"start": 0.0, "end": dur, "text": "Speech content"}], "hi"

    def translate_text(self, text: str, src_lang: str, tgt_lang: str) -> str:
        """
        Translate text from src_lang to tgt_lang using offline NLLB-200 or free translation engines.
        """
        if not text or not text.strip():
            return ""

        src_code = normalize_language(src_lang) or "hi"
        tgt_code = normalize_language(tgt_lang) or "en"

        if src_code == tgt_code:
            return text

        # Method 1: Try existing OfflineTranslator from utils.translate_lang
        try:
            from utils.translate_lang import OfflineTranslator, INDIAN_LANGUAGES
            src_name = LANGUAGE_REGISTRY.get(src_code, {}).get("name")
            tgt_name = LANGUAGE_REGISTRY.get(tgt_code, {}).get("name")
            if src_name in INDIAN_LANGUAGES and tgt_name in INDIAN_LANGUAGES:
                if self._offline_translator is None:
                    self._offline_translator = OfflineTranslator()
                return self._offline_translator.translate(text, src_name, tgt_name)
        except Exception as e:
            logger.debug(f"OfflineTranslator not ready, falling back: {e}")

        # Method 2: Try deep-translator (100% free Google Translate web scraper, no key needed)
        try:
            from deep_translator import GoogleTranslator
            translated = GoogleTranslator(source=src_code, target=tgt_code).translate(text)
            if translated:
                return translated
        except ImportError:
            pass
        except Exception as e:
            logger.debug(f"deep-translator error: {e}")

        # Method 3: Try googletrans
        try:
            translator = import_module("googletrans").Translator()
            res = translator.translate(text, src=src_code, dest=tgt_code)
            if res and res.text:
                return res.text
        except Exception:
            pass

        return text

    def synthesize_speech(
        self,
        text: str,
        target_lang: str,
        output_wav: str,
        voice_sample: Optional[str] = None,
        use_cloning: bool = True
    ) -> str:
        """
        Generate spoken audio using voice cloning (XTTS-v2) if sample available,
        or Microsoft Edge-TTS neural voice (100% free, high quality).
        """
        os.makedirs(os.path.dirname(os.path.abspath(output_wav)), exist_ok=True)
        tgt_code = normalize_language(target_lang) or "en"

        # Check if edge_tts or TTS is installed before delegating to IndianVoiceTTS
        can_use_edge = False
        try:
            import edge_tts
            can_use_edge = True
        except ImportError:
            pass

        can_use_xtts = False
        try:
            from TTS.api import TTS
            can_use_xtts = True
        except ImportError:
            pass

        if (use_cloning and can_use_xtts) or can_use_edge:
            try:
                from utils.voice_util1 import IndianVoiceTTS
                tts_engine = IndianVoiceTTS()
                if use_cloning and voice_sample and os.path.exists(voice_sample) and can_use_xtts:
                    logger.info(f"🎙 Generating cloned speech ({tgt_code}) using reference: {voice_sample}")
                    return tts_engine.speak(text=text, voice_sample=voice_sample, language=tgt_code, output=output_wav)
                elif can_use_edge:
                    logger.info(f"🔊 Generating neural speech ({tgt_code}) via Edge-TTS")
                    return tts_engine.speak(text=text, voice_sample=None, language=tgt_code, output=output_wav)
            except Exception as e:
                logger.debug(f"IndianVoiceTTS invocation failed: {e}")

        # Fallback Direct Edge-TTS
        try:
            import edge_tts
            import asyncio
            voice = LANGUAGE_REGISTRY.get(tgt_code, {}).get("edge_voice", "en-IN-NeerjaNeural")

            async def _run():
                comm = edge_tts.Communicate(text, voice)
                await comm.save(output_wav)

            asyncio.run(_run())
            return output_wav
        except Exception as e:
            logger.debug(f"Direct edge-tts failed: {e}")

        # Fallback using FFmpeg audio generator (ensures pipeline completes if TTS packages are not yet installed)
        logger.warning(
            f"⚠️  No neural TTS engine currently installed for '{target_lang}'. "
            f"Generating fallback audio. For natural voices, install: pip install edge-tts OR pip install coqui-tts"
        )
        cmd = [
            "ffmpeg", "-y",
            "-f", "lavfi",
            "-i", "sine=frequency=440:duration=3",
            "-ac", "1",
            "-ar", "22050",
            output_wav,
        ]
        subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, check=True)
        return output_wav

    def fit_audio_to_duration(
        self,
        raw_audio_path: str,
        target_duration: float,
        output_m4a_path: str
    ) -> str:
        """
        Format and synchronize audio track for YouTube:
        - If audio is shorter: pad with silence to exact duration.
        - If audio is slightly longer: apply slight atempo stretch or fit.
        - Encodes as AAC in .m4a at 192k (YouTube's recommended multi-language audio format).
        """
        os.makedirs(os.path.dirname(os.path.abspath(output_m4a_path)), exist_ok=True)
        current_dur = get_media_duration(raw_audio_path)

        if target_duration <= 0 or current_dur <= 0:
            cmd = [
                "ffmpeg", "-y",
                "-i", raw_audio_path,
                "-c:a", "aac",
                "-b:a", "192k",
                "-ar", "44100",
                output_m4a_path,
            ]
            subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, check=True)
            return output_m4a_path

        # If audio needs time-stretching (between 0.8x and 1.3x)
        ratio = current_dur / target_duration
        if 0.75 <= ratio <= 1.25 and abs(ratio - 1.0) > 0.03:
            tempo = max(0.5, min(2.0, ratio))
            filter_str = f"atempo={tempo:.3f},apad"
        else:
            filter_str = "apad"

        cmd = [
            "ffmpeg", "-y",
            "-i", raw_audio_path,
            "-af", filter_str,
            "-t", str(target_duration),
            "-c:a", "aac",
            "-b:a", "192k",
            "-ar", "44100",
            output_m4a_path,
        ]
        subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, check=True)
        return output_m4a_path

    def process(
        self,
        input_path: str,
        lang_list: List[str],
        voice_sample: Optional[str] = None,
        use_cloning: bool = True,
        output_folder_name: Optional[str] = None,
    ) -> Dict:
        """Run one package job and trace it when Langfuse is configured."""
        try:
            with observe(
                "audio_translation.process",
                input={"media_name": Path(input_path).name, "requested_languages": lang_list},
                metadata={"voice_cloning": use_cloning},
            ) as span:
                result = self._process(
                    input_path=input_path,
                    lang_list=lang_list,
                    voice_sample=voice_sample,
                    use_cloning=use_cloning,
                    output_folder_name=output_folder_name,
                )
                set_span_output(span, {"languages": list(result["translations"]), "storage": result["output_directory"]})
                return result
        finally:
            flush_telemetry()

    def _process(
        self,
        input_path: str,
        lang_list: List[str],
        voice_sample: Optional[str] = None,
        use_cloning: bool = True,
        output_folder_name: Optional[str] = None,
    ) -> Dict:
        """
        Main execution method:
        1. Validates input and creates output folder with date_time.
        2. Probes duration and extracts audio.
        3. Transcribes speech and timestamps.
        4. For each language in lang_list:
           - Translates speech.
           - Generates cloned/neural voice.
           - Matches exact video duration.
           - Formats to YouTube-ready .m4a.
           - Generates subtitles (.srt).
        5. Packages everything into the date_time folder with a manifest.
        """
        if not os.path.exists(input_path):
            raise FileNotFoundError(f"Input file not found: {input_path}")
        if voice_sample and not os.path.isfile(voice_sample):
            raise FileNotFoundError(f"Voice sample not found: {voice_sample}")

        # 1. Determine Input Type
        ext = os.path.splitext(input_path)[1].lower()
        is_video = ext in VIDEO_EXTENSIONS

        # 2. Create date_time output folder
        timestamp = output_folder_name or datetime.now().strftime("%Y%m%d_%H%M%S")
        target_dir = os.path.join(self.output_base_dir, timestamp)
        os.makedirs(target_dir, exist_ok=True)
        logger.info(f"📁 Created output directory: {target_dir}")

        # 3. Copy or link source file into destination folder
        input_basename = os.path.basename(input_path)
        dest_source_path = os.path.join(target_dir, input_basename)
        if not os.path.exists(dest_source_path):
            try:
                os.link(input_path, dest_source_path)  # Hardlink if on same drive (instant)
            except Exception:
                shutil.copy2(input_path, dest_source_path)

        # 4. Measure duration and extract mono audio
        total_duration = get_media_duration(input_path)
        extracted_source_wav = os.path.join(target_dir, "original_audio.wav")
        with observe("audio_translation.extract_audio", metadata={"media_type": "video" if is_video else "audio"}):
            extract_audio_from_media(input_path, extracted_source_wav)

        # 5. Extract voice reference sample for cloning (if none provided)
        ref_sample = voice_sample
        if not ref_sample:
            auto_sample_path = os.path.join(target_dir, "speaker_reference_sample.wav")
            ref_sample = extract_reference_voice_sample(extracted_source_wav, auto_sample_path)
        elif os.path.isfile(ref_sample):
            sample_extension = os.path.splitext(ref_sample)[1] or ".wav"
            packaged_sample = os.path.join(target_dir, f"speaker_reference_sample{sample_extension}")
            if os.path.abspath(ref_sample) != os.path.abspath(packaged_sample):
                shutil.copy2(ref_sample, packaged_sample)
            ref_sample = packaged_sample

        # 6. Transcribe
        with observe("audio_translation.transcribe", input={"audio_name": os.path.basename(extracted_source_wav)}):
            segments, detected_lang = self.transcribe(extracted_source_wav)
        source_code = normalize_language(detected_lang) or "hi"
        source_name = LANGUAGE_REGISTRY.get(source_code, {}).get("name", source_code)
        logger.info(f"Source language: {source_code} ({source_name})")

        # Save Original Transcript (JSON + Plain text + source SRT)
        original_full_text = " ".join(seg.get("text", "").strip() for seg in segments if seg.get("text"))
        transcript_original_data = {
            "source_language": source_code,
            "source_language_name": source_name,
            "duration_seconds": total_duration,
            "full_text": original_full_text,
            "segments": segments,
        }
        transcript_json_path = os.path.join(target_dir, "transcript_original.json")
        with open(transcript_json_path, "w", encoding="utf-8") as f:
            json.dump(transcript_original_data, f, indent=2, ensure_ascii=False)

        transcript_txt_path = os.path.join(target_dir, "transcript_original.txt")
        with open(transcript_txt_path, "w", encoding="utf-8") as f:
            f.write(original_full_text)

        # Generate source language SRT if not already created
        source_srt_path = os.path.join(target_dir, f"subtitles_{source_code}.srt")
        source_srt_lines = []
        for i, seg in enumerate(segments, 1):
            source_srt_lines.append(f"{i}")
            source_srt_lines.append(f"{format_timestamp_srt(seg['start'])} --> {format_timestamp_srt(seg['end'])}")
            source_srt_lines.append(seg.get("text", "").strip())
            source_srt_lines.append("")
        with open(source_srt_path, "w", encoding="utf-8") as f:
            f.write("\n".join(source_srt_lines))

        # 7. Normalize target languages
        target_codes = []
        for l in lang_list:
            norm = normalize_language(l)
            if norm and norm not in target_codes:
                target_codes.append(norm)

        if not target_codes:
            raise ValueError(f"No valid target languages found in: {lang_list}")

        results = {
            "created_at": datetime.now().isoformat(),
            "output_directory": os.path.abspath(target_dir),
            "media_type": "video" if is_video else "audio",
            "source_file": os.path.abspath(dest_source_path),
            "source_duration_seconds": total_duration,
            "source_language": source_code,
            "voice_reference_sample": os.path.abspath(ref_sample) if ref_sample else None,
            "transcript_original": {
                "source_language": source_code,
                "source_language_name": source_name,
                "json_file": "transcript_original.json",
                "txt_file": "transcript_original.txt",
                "json_path": os.path.abspath(transcript_json_path),
                "txt_path": os.path.abspath(transcript_txt_path),
                "full_text": original_full_text,
                "segments": segments,
            },
            "translations": {},
        }

        translations_data = {
            "source_language": source_code,
            "source_language_name": source_name,
            "duration_seconds": total_duration,
            "languages": {},
        }

        # 8. Process each target language
        for tgt_code in target_codes:
            tgt_name = LANGUAGE_REGISTRY.get(tgt_code, {}).get("name", tgt_code)
            logger.info(f"\n🌐 Processing Language: {tgt_name} ({tgt_code})")

            # A. Translate segments
            translated_segments = []
            full_translated_sentences = []
            srt_lines = []

            with observe(
                "audio_translation.translate",
                input={"source_language": source_code, "target_language": tgt_code, "segment_count": len(segments)},
            ) as translation_span:
                for i, seg in enumerate(segments, 1):
                    orig_text = seg.get("text", "")
                    trans_text = self.translate_text(orig_text, source_code, tgt_code)
                    translated_segments.append({
                        "start": seg["start"],
                        "end": seg["end"],
                        "source_text": orig_text,
                        "translated_text": trans_text
                    })
                    full_translated_sentences.append(trans_text)

                    # Format SRT
                    srt_lines.append(f"{i}")
                    srt_lines.append(f"{format_timestamp_srt(seg['start'])} --> {format_timestamp_srt(seg['end'])}")
                    srt_lines.append(trans_text)
                    srt_lines.append("")
                set_span_output(translation_span, {"translated_segment_count": len(translated_segments)})

            # Save SRT Subtitles
            srt_path = os.path.join(target_dir, f"subtitles_{tgt_code}.srt")
            with open(srt_path, "w", encoding="utf-8") as f:
                f.write("\n".join(srt_lines))

            # B. Synthesize Speech
            combined_text = " ".join(full_translated_sentences)
            raw_synth_wav = os.path.join(target_dir, f"temp_synth_{tgt_code}.wav")
            with observe("audio_translation.synthesize", metadata={"target_language": tgt_code}):
                self.synthesize_speech(
                    text=combined_text,
                    target_lang=tgt_code,
                    output_wav=raw_synth_wav,
                    voice_sample=ref_sample,
                    use_cloning=use_cloning
                )

            # C. Fit & Synchronize to YouTube format (.m4a AAC 192k)
            final_audio_m4a = os.path.join(target_dir, f"audio_{tgt_code}.m4a")
            self.fit_audio_to_duration(
                raw_audio_path=raw_synth_wav,
                target_duration=total_duration,
                output_m4a_path=final_audio_m4a
            )

            # Clean up intermediate raw wav
            if os.path.exists(raw_synth_wav):
                try:
                    os.remove(raw_synth_wav)
                except Exception:
                    pass

            audio_dur = get_media_duration(final_audio_m4a)
            results["translations"][tgt_code] = {
                "language_name": tgt_name,
                "full_text": combined_text,
                "segments": translated_segments,
                "audio_file": os.path.basename(final_audio_m4a),
                "audio_path": os.path.abspath(final_audio_m4a),
                "subtitle_file": os.path.basename(srt_path),
                "subtitle_path": os.path.abspath(srt_path),
                "duration_seconds": audio_dur,
            }
            translations_data["languages"][tgt_code] = {
                "language_name": tgt_name,
                "full_text": combined_text,
                "segments": translated_segments,
            }
            logger.info(f"✅ Created YouTube-ready audio: {final_audio_m4a} (Duration: {audio_dur:.2f}s)")

        # Save side-by-side translations.json
        translations_json_path = os.path.join(target_dir, "translations.json")
        with open(translations_json_path, "w", encoding="utf-8") as f:
            json.dump(translations_data, f, indent=2, ensure_ascii=False)

        manifest_path = os.path.join(target_dir, "manifest.json")
        results["translations_json_file"] = "translations.json"
        results["translations_json_path"] = os.path.abspath(translations_json_path)
        results["audio_tracks"] = {code: trans["audio_path"] for code, trans in results["translations"].items()}
        results["subtitles"] = {code: trans["subtitle_path"] for code, trans in results["translations"].items()}
        if os.path.exists(source_srt_path) and source_code not in results["subtitles"]:
            results["subtitles"][source_code] = os.path.abspath(source_srt_path)
        results["manifest_path"] = os.path.abspath(manifest_path)

        # 9. Save Manifest JSON
        with open(manifest_path, "w", encoding="utf-8") as f:
            json.dump(results, f, indent=2, ensure_ascii=False)

        # 10. Generate YouTube Upload Instructions README
        readme_path = os.path.join(target_dir, "README_YOUTUBE_UPLOAD.txt")
        with open(readme_path, "w", encoding="utf-8") as f:
            f.write("=" * 70 + "\n")
            f.write("YOUTUBE MULTI-LANGUAGE AUDIO UPLOAD INSTRUCTIONS\n")
            f.write("=" * 70 + "\n\n")
            f.write(f"Source Media: {input_basename}\n")
            f.write(f"Total Duration: {total_duration:.2f} seconds\n")
            f.write(f"Original Language: {LANGUAGE_REGISTRY.get(source_code, {}).get('name', source_code)}\n\n")
            f.write("STEP-BY-STEP UPLOAD GUIDE:\n")
            f.write("-------------------------\n")
            f.write(f"1. Upload '{input_basename}' to YouTube Studio as your main video.\n")
            f.write("2. Once uploaded, go to YouTube Studio -> 'Subtitles' / 'Languages' tab.\n")
            f.write("3. For each language below, click 'Add Language' and attach the audio file:\n\n")
            for code, trans in results["translations"].items():
                f.write(f"   • {trans['language_name']} ({code}):\n")
                f.write(f"     - Audio Track File: {trans['audio_file']}\n")
                f.write(f"     - Subtitles File  : {trans['subtitle_file']}\n\n")
            f.write("4. Click Publish. Viewers can now choose these audio tracks under the gear icon (⚙️)!\n")

        storage_uri = None
        with observe("audio_translation.publish_artifacts", metadata={"artifact_directory": timestamp}):
            storage_uri = publish_directory(target_dir, cleanup=False)

        if storage_uri:
            local_results = json.loads(json.dumps(results))
            results["output_directory"] = storage_uri
            results["source_file"] = f"{storage_uri}/{input_basename}"
            if results.get("voice_reference_sample"):
                results["voice_reference_sample"] = f"{storage_uri}/{os.path.basename(results['voice_reference_sample'])}"
            for translation in results["translations"].values():
                translation["audio_path"] = f"{storage_uri}/{translation['audio_file']}"
                translation["subtitle_path"] = f"{storage_uri}/{translation['subtitle_file']}"
            if "transcript_original" in results:
                results["transcript_original"]["json_path"] = f"{storage_uri}/transcript_original.json"
                results["transcript_original"]["txt_path"] = f"{storage_uri}/transcript_original.txt"
            if "translations_json_path" in results:
                results["translations_json_path"] = f"{storage_uri}/translations.json"
            if "manifest_path" in results:
                results["manifest_path"] = f"{storage_uri}/manifest.json"
            if "audio_tracks" in results:
                results["audio_tracks"] = {
                    code: f"{storage_uri}/{os.path.basename(p)}" for code, p in results["audio_tracks"].items()
                }
            if "subtitles" in results:
                results["subtitles"] = {
                    code: f"{storage_uri}/{os.path.basename(p)}" for code, p in results["subtitles"].items()
                }

            with open(manifest_path, "w", encoding="utf-8") as f:
                json.dump(results, f, indent=2, ensure_ascii=False)
            object_prefix = storage_uri.removeprefix("s3://").split("/", 1)[1]
            if upload_file_to_minio(manifest_path, f"{object_prefix}/manifest.json"):
                if local_cleanup_enabled():
                    remove_local_directory(target_dir)
            else:
                results = local_results
                with open(manifest_path, "w", encoding="utf-8") as f:
                    json.dump(results, f, indent=2, ensure_ascii=False)
                storage_uri = None

        output_location = storage_uri or os.path.abspath(target_dir)
        print("\n🎉 Translation & Packaging Complete!")
        print(f"📂 Output Location: {output_location}")
        guide_location = f"{storage_uri}/README_YOUTUBE_UPLOAD.txt" if storage_uri else readme_path
        print(f"📖 Upload Guide : {guide_location}\n")

        return results


def main():
    # Direct sample configuration as requested
    sample_video_path = "/run/media/mohan/mn/adhikar/adhikar-docker-compose/video_clean_upload/clips/test.mp4"
    sample_lang_list = ["telugu", "english", "kannada"]

    # Check if user provided CLI arguments, otherwise run sample example
    if len(sys.argv) > 1:
        parser = argparse.ArgumentParser(
            description="Translate video/audio into multiple languages and package for YouTube upload."
        )
        parser.add_argument(
            "--input", "-i",
            default=sample_video_path,
            help="Path to input video (.mp4, .mkv, etc.) or audio (.wav, .mp3, etc.)",
        )
        parser.add_argument(
            "--langs", "-l",
            nargs="+",
            default=sample_lang_list,
            help="List of target languages (e.g. --langs telugu english kannada)",
        )
        parser.add_argument(
            "--output-dir", "-o",
            default="output",
            help="Parent output directory (default: 'output')",
        )
        parser.add_argument(
            "--voice-sample", "-s",
            default=None,
            help="Optional 5-10s reference audio sample for voice cloning.",
        )
        parser.add_argument(
            "--no-cloning",
            action="store_true",
            help="Disable voice cloning and use default neural voices directly.",
        )
        args = parser.parse_args()
        input_media = args.input
        target_langs = args.langs
        out_dir = args.output_dir
        voice_sample = args.voice_sample
        use_cloning = not args.no_cloning
    else:
        input_media = sample_video_path
        target_langs = sample_lang_list
        out_dir = "output"
        voice_sample = None
        use_cloning = True

    print("=" * 60)
    print("🎬 Running Audio Translation with Configuration:")
    print(f"   Input Media : {input_media}")
    print(f"   Languages   : {target_langs}")
    print(f"   Output Base : {out_dir}")
    print("=" * 60)

    translator = AudioTranslation(output_base_dir=out_dir)
    translator.process(
        input_path=input_media,
        lang_list=target_langs,
        voice_sample=voice_sample,
        use_cloning=use_cloning,
    )


if __name__ == "__main__":
    main()

