#!/usr/bin/env python3
"""
text_to_voice.py
================
Consolidated Text-to-Speech (TTS) module providing three TTS classes for Indian
and English speech synthesis. None of these classes translate text; input text
must already be in the target language (translation is handled upstream by
``utils.audio_translation`` / ``utils.lang_translate``).

Classes Included
----------------
1. ``IndianVoiceTTS`` (RECOMMENDED FOR THIS PIPELINE)
   - Purpose: Dual-mode TTS using Microsoft Edge-TTS neural voices by default
     (fast, zero GPU, native voices for 11 languages) with optional local voice
     cloning via Coqui XTTS-v2.
   - Best when: You want reliable, fast, multi-language dubbing in
     ``pipeline_flow.py`` with minimal RAM/VRAM overhead and accurate numbers,
     acronyms, and long-form speech.
   - Trade-off: Default mode requires internet and uses Microsoft Edge's free
     unofficial Read Aloud endpoint (proprietary service, no billing/API key).

2. ``IndicParlerTTS`` (BEST FOR 100% OPEN-SOURCE & OFFLINE / COMMERCIAL USE)
   - Purpose: Local transformer TTS built on ``ai4bharat/indic-parler-tts``
     supporting 21+ Indian languages plus English with prompt-controlled voice
     style and emotion.
   - Best when: You need permissive open-source licensing (Apache 2.0), full
     offline execution, or commercial-safe local synthesis, and you have a CUDA
     GPU (>= 4 GB VRAM in float16) and synthesize sentence-by-sentence.
   - Trade-off: Heavyweight (~938M parameters); slow on CPU and unsuitable for
     un-chunked multi-minute text in a single ``generate()`` call.

3. ``TextToVoice`` (LEGACY COQUI TTS WRAPPER)
   - Purpose: Early single-class Coqui TTS wrapper mapping Indian languages to
     ``xtts_v2`` and English to ``tacotron2-DDC``.
   - Best when: Maintained only for backward compatibility/reference. Prefer
     ``IndianVoiceTTS`` or ``IndicParlerTTS`` for new work (XTTS-v2 weights are
     CPML non-commercial by default and only support ``en`` and ``hi`` natively
     among Indian languages).

Packages & Model Downloads Required
-----------------------------------
- ``IndianVoiceTTS`` (default Edge-TTS mode):
    pip install edge-tts langdetect
    No local model download (~0 MB disk; requires internet at runtime).

- ``IndianVoiceTTS`` (voice cloning mode) / ``TextToVoice`` (Coqui TTS):
    pip install coqui-tts torch
    Auto-downloaded on first use into ``~/.local/share/tts/``:
      * ``tts_models/multilingual/multi-dataset/xtts_v2`` (~1.8-2.0 GB, CPML license)
      * ``tts_models/en/ljspeech/tacotron2-DDC`` (~100 MB, English only in TextToVoice)

- ``IndicParlerTTS`` (AI4Bharat Indic Parler-TTS):
    pip install parler-tts transformers torch soundfile
    Auto-downloaded on first use from HuggingFace Hub (``~/.cache/huggingface/``):
      * ``ai4bharat/indic-parler-tts`` (~938M params, ~2-3.8 GB depending on dtype, Apache 2.0)
      * Its text-encoder tokenizer (fetched automatically via ``model.config.text_encoder._name_or_path``)
    Optional: Langfuse prompt ``indic_parler_voice_description`` when ``voice_description``
    is omitted (or pass ``voice_description="..."`` directly).
"""

from __future__ import annotations

import asyncio
import os
import sys
from pathlib import Path
from typing import Any, Dict, Optional

from utils.common_util import INDIAN_LANGUAGES_LIST


async def _install(package: str) -> None:
    """Install a pip package into the active interpreter asynchronously."""
    proc = await asyncio.create_subprocess_exec(
        sys.executable, "-m", "pip", "install", package, "--break-system-packages", "-q"
    )
    await proc.communicate()


async def ensure_deps(voice_cloning: bool = False) -> None:
    """Install runtime dependencies required by IndianVoiceTTS if missing."""
    core = {
        "edge-tts": "edge_tts",
        "langdetect": "langdetect",
    }
    for pip_name, import_name in core.items():
        try:
            __import__(import_name)
        except ImportError:
            print(f"  📦 Installing {pip_name}…")
            await _install(pip_name)

    if voice_cloning:
        try:
            from TTS.api import TTS  # noqa: F401
        except ImportError:
            print("  📦 Installing Coqui TTS (≈ 2 GB one-time download)…")
            await _install("coqui-tts")


# Edge-TTS neural voices (Microsoft Edge Read Aloud, free without API key)
EDGE_VOICES: Dict[str, str] = {
    "hi": "hi-IN-SwaraNeural",     # Hindi
    "ta": "ta-IN-PallaviNeural",   # Tamil
    "te": "te-IN-ShrutiNeural",    # Telugu
    "kn": "kn-IN-SapnaNeural",     # Kannada
    "ml": "ml-IN-SobhanaNeural",   # Malayalam
    "bn": "bn-IN-TanishaaNeural",  # Bengali
    "mr": "mr-IN-AarohiNeural",    # Marathi
    "gu": "gu-IN-DhwaniNeural",    # Gujarati
    "pa": "pa-IN-SoniaNeural",     # Punjabi
    "ur": "ur-IN-GulNeural",       # Urdu
    "en": "en-IN-NeerjaNeural",    # English (India)
}

LANG_NAMES: Dict[str, str] = {
    "hi": "Hindi",    "ta": "Tamil",     "te": "Telugu",
    "kn": "Kannada",  "ml": "Malayalam", "bn": "Bengali",
    "mr": "Marathi",  "gu": "Gujarati",  "pa": "Punjabi",
    "ur": "Urdu",     "en": "English",
}

# Coqui XTTS v2 natively supports: en, es, fr, de, it, pt, pl, tr, ru, nl, cs, ar, zh, hu, ko, ja, hi.
# Other Indic languages fall back to 'hi'.
XTTS_LANG_MAP: Dict[str, str] = {
    "hi": "hi", "mr": "hi", "gu": "hi", "pa": "hi",
    "ur": "hi", "bn": "hi", "kn": "hi", "ml": "hi",
    "te": "hi", "ta": "hi", "en": "en",
}


class IndianVoiceTTS:
    """
    Recommended TTS engine for ``pipeline_flow.py`` with two modes:

    1. **Default voice (``edge-tts``)**: Free Microsoft Edge Read Aloud neural
       voices for 11 Indian languages + English. Requires internet, zero local
       model download, fast CPU execution.
    2. **Voice cloning (Coqui ``XTTS-v2``)**: Local/offline voice cloning from a
       5-10s reference clip (falls back to ``edge-tts`` on error).

    Download / setup:
      - Default mode: ``pip install edge-tts langdetect`` (no model weights).
      - Cloning mode: ``pip install coqui-tts torch``; automatically downloads
        ``tts_models/multilingual/multi-dataset/xtts_v2`` (~2 GB, CPML license).
    """

    async def detect_language(self, text: str) -> str:
        """Detect language ISO code (falls back to 'hi' if undetected/unsupported)."""
        try:
            from langdetect import detect
            lang = await asyncio.to_thread(detect, text)
            return lang if lang in EDGE_VOICES else "hi"
        except Exception:
            return "hi"

    async def speak_default(
        self,
        text: str,
        language: Optional[str] = None,
        output: str = "output.wav",
    ) -> str:
        """Synthesize speech using Microsoft Edge-TTS free neural voices."""
        await ensure_deps(voice_cloning=False)
        import edge_tts

        if language is None:
            language = await self.detect_language(text)
            print(f"  🔍 Detected : {LANG_NAMES.get(language, language)}")

        voice = EDGE_VOICES.get(language, EDGE_VOICES["hi"])
        print(f"  🗣  Voice   : {voice}")
        print(f"  📝 Text    : {text[:70]}{'…' if len(text) > 70 else ''}")

        communicate = edge_tts.Communicate(text, voice)
        await communicate.save(output)
        print(f"  ✅ Saved   : {output}")
        return output

    async def speak_cloned(
        self,
        text: str,
        voice_sample: str,
        language: Optional[str] = None,
        output: str = "output.wav",
    ) -> str:
        """Clone speaker voice from ``voice_sample`` using local Coqui XTTS-v2."""
        if not os.path.exists(voice_sample):
            print(f"  ❌ Voice sample not found : {voice_sample}")
            print("  🔄 Falling back to default voice…")
            return await self.speak_default(text, language, output)

        await ensure_deps(voice_cloning=True)

        if language is None:
            language = await self.detect_language(text)
            print(f"  🔍 Detected  : {LANG_NAMES.get(language, language)}")

        xtts_lang = XTTS_LANG_MAP.get(language, "hi")
        print(f"  🎙  Reference : {Path(voice_sample).name}")
        print(f"  📝 Text      : {text[:70]}{'…' if len(text) > 70 else ''}")
        print(f"  🔧 Language  : {language} → XTTS: {xtts_lang}")
        print("  ⏳ Loading XTTS v2 (first run downloads ~2 GB)…")

        def _synthesize_cloned() -> str:
            import torch
            from TTS.api import TTS

            device = "cuda" if torch.cuda.is_available() else "cpu"
            print(f"  💻 Device    : {device.upper()}")

            tts_engine = TTS("tts_models/multilingual/multi-dataset/xtts_v2").to(device)
            tts_engine.tts_to_file(
                text=text,
                speaker_wav=voice_sample,
                language=xtts_lang,
                file_path=output,
            )
            return output

        try:
            await asyncio.to_thread(_synthesize_cloned)
            print(f"  ✅ Saved : {output}")
            return output

        except Exception as exc:
            print(f"  ❌ Voice cloning error : {exc}")
            print("  🔄 Falling back to default voice…")
            return await self.speak_default(text, language, output)

    async def speak(
        self,
        text: str,
        voice_sample: Optional[str] = None,
        language: Optional[str] = None,
        output: str = "output.wav",
    ) -> str:
        """Synthesize speech using voice cloning if ``voice_sample`` is given, else Edge-TTS."""
        print("\n" + "─" * 50)
        if voice_sample:
            print("🎙  Mode: VOICE CLONING")
            return await self.speak_cloned(text, voice_sample, language, output)
        print("🔊  Mode: DEFAULT VOICE")
        return await self.speak_default(text, language, output)

    async def list_voices(self) -> None:
        """Print all configured Edge-TTS voices."""
        print("\n" + "═" * 52)
        print(f"  {'CODE':<5}  {'LANGUAGE':<12}  VOICE")
        print("─" * 52)
        for code, voice in EDGE_VOICES.items():
            name = LANG_NAMES.get(code, "")
            print(f"  {code:<5}  {name:<12}  {voice}")
        print("═" * 52)


class IndicParlerTTS:
    """
    100% open-source (Apache 2.0) local TTS powered by ``ai4bharat/indic-parler-tts``.

    Best choice when you need offline, commercial-safe synthesis across 21+ Indian
    languages with prompt-controlled speaker style and emotion. Requires a CUDA GPU
    (loads in ``float16`` by default on CUDA to fit within 4 GB VRAM) and short
    sentence-level inputs.

    Download / setup:
      - ``pip install parler-tts transformers torch soundfile``
      - Model: ``ai4bharat/indic-parler-tts`` (~938M params, ~2-3.8 GB on HuggingFace Hub).
      - Voice prompt: pass ``voice_description`` directly or configure
        ``indic_parler_voice_description`` in Langfuse.
    """

    DEFAULT_VOICE_DESCRIPTION = (
        "A clear, expressive speaker delivers speech at a moderate pace in a quiet recording environment."
    )

    def __init__(
        self,
        model_id: str = "ai4bharat/indic-parler-tts",
        torch_dtype: Optional[Any] = None,
    ) -> None:
        import torch
        from parler_tts import ParlerTTSForConditionalGeneration
        from transformers import AutoTokenizer

        self.device = "cuda:0" if torch.cuda.is_available() else "cpu"
        if torch_dtype is None:
            torch_dtype = torch.float16 if self.device.startswith("cuda") else torch.float32

        self.model = ParlerTTSForConditionalGeneration.from_pretrained(
            model_id,
            torch_dtype=torch_dtype,
        ).to(self.device)

        self.tokenizer = AutoTokenizer.from_pretrained(model_id)
        self.description_tokenizer = AutoTokenizer.from_pretrained(
            self.model.config.text_encoder._name_or_path
        )

        self.supported_languages: Dict[str, str] = {
            "Assamese": "as",
            "Bengali": "bn",
            "Bodo": "brx",
            "Dogri": "doi",
            "English": "en",
            "Gujarati": "gu",
            "Hindi": "hi",
            "Kannada": "kn",
            "Konkani": "kok",
            "Maithili": "mai",
            "Malayalam": "ml",
            "Manipuri": "mni",
            "Marathi": "mr",
            "Nepali": "ne",
            "Odia": "or",
            "Punjabi": "pa",
            "Sanskrit": "sa",
            "Santali": "sat",
            "Sindhi": "sd",
            "Tamil": "ta",
            "Telugu": "te",
            "Urdu": "ur",
        }

        self.emotion_supported = [
            "Assamese", "Bengali", "Bodo", "Dogri", "Kannada",
            "Malayalam", "Marathi", "Sanskrit", "Nepali", "Tamil",
        ]

    async def text_to_speech(
        self,
        text: str,
        output_file: str,
        voice_description: Optional[str] = None,
        language: Optional[str] = None,
        emotion: Optional[str] = None,
    ) -> str:
        """Generate speech from text using ``ai4bharat/indic-parler-tts``."""
        import soundfile as sf

        if voice_description is None:
            try:
                from utils.integrations import get_managed_prompt
                voice_description = get_managed_prompt("indic_parler_voice_description").compile()
            except Exception:
                voice_description = self.DEFAULT_VOICE_DESCRIPTION

        if emotion and language in self.emotion_supported:
            emotions = [
                "Command", "Anger", "Narration", "Conversation",
                "Disgust", "Fear", "Happy", "Neutral", "News", "Sad", "Surprise",
            ]
            if emotion in emotions:
                voice_description += f" with {emotion.lower()} emotion"

        def _generate() -> None:
            description_input_ids = self.description_tokenizer(
                voice_description, return_tensors="pt"
            ).input_ids.to(self.device)

            prompt_input_ids = self.tokenizer(
                text, return_tensors="pt"
            ).input_ids.to(self.device)

            generation = self.model.generate(
                input_ids=description_input_ids,
                prompt_input_ids=prompt_input_ids,
            )

            audio_arr = generation.cpu().numpy().squeeze()
            os.makedirs(os.path.dirname(os.path.abspath(output_file)), exist_ok=True)
            sf.write(output_file, audio_arr, self.model.config.sampling_rate)

        await asyncio.to_thread(_generate)
        print(f"✅ Audio saved to: {output_file}")
        print(f"   Language: {language if language else 'Auto-detected'}")
        print(f"   Sample rate: {self.model.config.sampling_rate} Hz")
        return output_file


class TextToVoice:
    """
    Legacy Coqui TTS wrapper mapping Indian languages to XTTS-v2 and English to
    Tacotron2-DDC. Kept for backward compatibility; prefer ``IndianVoiceTTS``
    (or ``IndicParlerTTS`` for Apache-2.0 offline Indic synthesis).

    Download / setup:
      - ``pip install coqui-tts``
      - Models auto-downloaded to ``~/.local/share/tts/``:
          * ``tts_models/multilingual/multi-dataset/xtts_v2`` (~2 GB, CPML license;
            natively supports ``en`` and ``hi`` among Indian languages)
          * ``tts_models/en/ljspeech/tacotron2-DDC`` (~100 MB, English)
    """

    def __init__(self) -> None:
        self.language_models: Dict[str, str] = {
            "Hindi": "tts_models/multilingual/multi-dataset/xtts_v2",
            "English": "tts_models/en/ljspeech/tacotron2-DDC",
            "Bengali": "tts_models/multilingual/multi-dataset/xtts_v2",
            "Marathi": "tts_models/multilingual/multi-dataset/xtts_v2",
            "Telugu": "tts_models/multilingual/multi-dataset/xtts_v2",
            "Tamil": "tts_models/multilingual/multi-dataset/xtts_v2",
            "Gujarati": "tts_models/multilingual/multi-dataset/xtts_v2",
            "Urdu": "tts_models/multilingual/multi-dataset/xtts_v2",
            "Kannada": "tts_models/multilingual/multi-dataset/xtts_v2",
            "Odia": "tts_models/multilingual/multi-dataset/xtts_v2",
            "Malayalam": "tts_models/multilingual/multi-dataset/xtts_v2",
            "Punjabi": "tts_models/multilingual/multi-dataset/xtts_v2",
            "Assamese": "tts_models/multilingual/multi-dataset/xtts_v2",
        }

    async def text_to_voice(
        self,
        text: str,
        lang: str,
        gender: Optional[str] = None,
        output_file: str = "output.wav",
        reference_audio: Optional[str] = None,
    ) -> str:
        """Convert text to speech for a language in ``INDIAN_LANGUAGES_LIST``."""
        from TTS.api import TTS

        if lang not in INDIAN_LANGUAGES_LIST:
            raise ValueError(f"Language '{lang}' not supported. Supported: {INDIAN_LANGUAGES_LIST}")
        model_name = self.language_models.get(lang)
        if not model_name:
            raise ValueError(f"No Coqui TTS model available for language: {lang}")

        def _synthesize() -> str:
            tts = TTS(model_name)
            selected_gender = gender or "male"
            speakers = tts.speakers if hasattr(tts, "speakers") else []
            selected_speaker = None

            if reference_audio:
                tts.tts_to_file(
                    text=text,
                    file_path=output_file,
                    speaker_wav=reference_audio,
                )
                return output_file

            if speakers:
                for speaker in speakers:
                    if selected_gender.lower() in speaker.lower():
                        selected_speaker = speaker
                        break
                if not selected_speaker:
                    selected_speaker = speakers[0]

            tts.tts_to_file(
                text=text,
                speaker=selected_speaker,
                file_path=output_file,
            )
            return output_file

        return await asyncio.to_thread(_synthesize)


__all__ = [
    "IndianVoiceTTS",
    "IndicParlerTTS",
    "TextToVoice",
    "EDGE_VOICES",
    "LANG_NAMES",
    "XTTS_LANG_MAP",
    "ensure_deps",
]


async def _main() -> None:
    tts = IndianVoiceTTS()
    await tts.list_voices()


if __name__ == "__main__":
    asyncio.run(_main())
