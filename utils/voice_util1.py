#!/usr/bin/env python3
"""
Indian Voice TTS
================
Text-to-Speech with optional Voice Cloning for Indian Languages.
100% Free & Open Source — no logins, no API keys, no gated models.

Default voice  → edge-tts       (Microsoft cloud, free, no login)
Voice cloning  → Coqui XTTS v2  (local model, open-weight, no HuggingFace gate)
Lang detection → langdetect     (pure Python, no network after install)

Run:
    python indian_tts.py

Or import:
    from indian_tts import IndianVoiceTTS
    tts = IndianVoiceTTS()
    tts.speak("नमस्ते", output="hello.wav")
    tts.speak("नमस्ते", voice_sample="my_voice.mp3", output="cloned.wav")
"""

import os
import sys
import subprocess
import asyncio
from pathlib import Path


# ─────────────────────────────────────────────────────────────────────────────
# DEPENDENCY BOOTSTRAP
# ─────────────────────────────────────────────────────────────────────────────

def _install(package: str):
    """Silently install a pip package."""
    subprocess.run(
        [sys.executable, "-m", "pip", "install", package,
         "--break-system-packages", "-q"],
        check=False
    )


def ensure_deps(voice_cloning: bool = False):
    """
    Auto-install required packages.
    voice_cloning=True also installs the heavy Coqui TTS stack.
    """
    core = {
        "edge-tts":   "edge_tts",
        "langdetect": "langdetect",
    }
    for pip_name, import_name in core.items():
        try:
            __import__(import_name)
        except ImportError:
            print(f"  📦 Installing {pip_name}…")
            _install(pip_name)

    if voice_cloning:
        try:
            from TTS.api import TTS  # noqa: F401
        except ImportError:
            print("  📦 Installing Coqui TTS (≈ 2 GB one-time download)…")
            _install("TTS")


# ─────────────────────────────────────────────────────────────────────────────
# LANGUAGE TABLES
# ─────────────────────────────────────────────────────────────────────────────

# Edge-TTS neural voices — Microsoft free cloud, no key needed
EDGE_VOICES = {
    "hi": "hi-IN-SwaraNeural",     # Hindi
    "ta": "ta-IN-PallaviNeural",   # Tamil
    "te": "te-IN-ShrutisNeural",   # Telugu
    "kn": "kn-IN-SapnaNeural",     # Kannada
    "ml": "ml-IN-SobhanaNeural",   # Malayalam
    "bn": "bn-IN-TanishaaNeural",  # Bengali
    "mr": "mr-IN-AarohiNeural",    # Marathi
    "gu": "gu-IN-DhwaniNeural",    # Gujarati
    "pa": "pa-IN-SoniaNeural",     # Punjabi
    "ur": "ur-IN-GulNeural",       # Urdu
    "en": "en-IN-NeerjaNeural",    # English (India)
}

LANG_NAMES = {
    "hi": "Hindi",    "ta": "Tamil",     "te": "Telugu",
    "kn": "Kannada",  "ml": "Malayalam", "bn": "Bengali",
    "mr": "Marathi",  "gu": "Gujarati",  "pa": "Punjabi",
    "ur": "Urdu",     "en": "English",
}

# Coqui XTTS v2 natively supports: en, es, fr, de, it, pt, pl, tr, ru, nl, cs, ar, zh, hu, ko, ja, hi
# All other Indian scripts are mapped to 'hi' (closest supported language)
XTTS_LANG_MAP = {
    "hi": "hi", "mr": "hi", "gu": "hi", "pa": "hi",
    "ur": "hi", "bn": "hi", "kn": "hi", "ml": "hi",
    "te": "hi", "ta": "hi", "en": "en",
}


# ─────────────────────────────────────────────────────────────────────────────
# CORE CLASS
# ─────────────────────────────────────────────────────────────────────────────

class IndianVoiceTTS:
    """
    Indian Language TTS with two modes:

      Mode 1 — Default voice  : edge-tts, fast, needs internet
      Mode 2 — Voice cloning  : Coqui XTTS v2, offline after first download

    The Coqui XTTS v2 model is NOT gated — it is a fully public model
    at huggingface.co/coqui/XTTS-v2, no login or approval needed.
    (Do NOT use ai4bharat/indic-parler-tts — that one IS gated.)
    """

    # ── language detection ────────────────────────────────────────────────────

    def detect_language(self, text: str) -> str:
        """Return a language code like 'hi', 'ta', 'te', etc."""
        try:
            from langdetect import detect
            lang = detect(text)
            return lang if lang in EDGE_VOICES else "hi"
        except Exception:
            return "hi"

    # ── mode 1 : default voice (edge-tts) ────────────────────────────────────

    def speak_default(self, text: str,
                      language: str = None,
                      output: str = "output.wav") -> str:
        """
        Generate speech with a free Microsoft Edge-TTS neural voice.
        No login, no API key needed — uses the same engine as Edge browser.
        Requires an internet connection.
        """
        ensure_deps(voice_cloning=False)
        import edge_tts

        if language is None:
            language = self.detect_language(text)
            print(f"  🔍 Detected : {LANG_NAMES.get(language, language)}")

        voice = EDGE_VOICES.get(language, EDGE_VOICES["hi"])
        print(f"  🗣  Voice   : {voice}")
        print(f"  📝 Text    : {text[:70]}{'…' if len(text) > 70 else ''}")

        async def _run():
            communicate = edge_tts.Communicate(text, voice)
            await communicate.save(output)

        asyncio.run(_run())
        print(f"  ✅ Saved   : {output}")
        return output

    # ── mode 2 : voice cloning (Coqui XTTS v2) ───────────────────────────────

    def speak_cloned(self, text: str,
                     voice_sample: str,
                     language: str = None,
                     output: str = "output.wav") -> str:
        """
        Clone a voice from a short reference audio clip and speak the text.

        Uses Coqui XTTS v2 — a fully open-weight multilingual model.
        Model card: huggingface.co/coqui/XTTS-v2  (public, no gate).

        voice_sample : path to 5–10 s of clear speech (any audio format).
        First run downloads the model (~2 GB) once.
        GPU is optional — works on CPU, just slower (~60 s/sentence).
        """
        if not os.path.exists(voice_sample):
            print(f"  ❌ Voice sample not found : {voice_sample}")
            print("  🔄 Falling back to default voice…")
            return self.speak_default(text, language, output)

        ensure_deps(voice_cloning=True)

        if language is None:
            language = self.detect_language(text)
            print(f"  🔍 Detected  : {LANG_NAMES.get(language, language)}")

        xtts_lang = XTTS_LANG_MAP.get(language, "hi")
        print(f"  🎙  Reference : {Path(voice_sample).name}")
        print(f"  📝 Text      : {text[:70]}{'…' if len(text) > 70 else ''}")
        print(f"  🔧 Language  : {language} → XTTS: {xtts_lang}")
        print("  ⏳ Loading XTTS v2 (first run downloads ~2 GB)…")

        try:
            import torch
            from TTS.api import TTS

            device = "cuda" if torch.cuda.is_available() else "cpu"
            print(f"  💻 Device    : {device.upper()}")

            # "tts_models/multilingual/multi-dataset/xtts_v2"
            # → public HuggingFace model, no access request needed
            tts_engine = TTS(
                "tts_models/multilingual/multi-dataset/xtts_v2"
            ).to(device)

            tts_engine.tts_to_file(
                text=text,
                speaker_wav=voice_sample,
                language=xtts_lang,
                file_path=output,
            )

            print(f"  ✅ Saved : {output}")
            return output

        except Exception as e:
            print(f"  ❌ Voice cloning error : {e}")
            print("  🔄 Falling back to default voice…")
            return self.speak_default(text, language, output)

    # ── main entry point ──────────────────────────────────────────────────────

    def speak(self, text: str,
              voice_sample: str = None,
              language: str = None,
              output: str = "output.wav") -> str:
        """
        Speak Indian-language text, with or without voice cloning.

        Parameters
        ----------
        text         : Text in any Indian language.
        voice_sample : (optional) Path to a 5–10 s audio clip.
                       Provided  → voice is cloned (Coqui XTTS v2, offline).
                       Omitted   → default neural voice (Edge-TTS, online).
        language     : 'hi' | 'ta' | 'te' | 'kn' | 'ml' | 'bn' |
                       'mr' | 'gu' | 'pa' | 'ur' | 'en'
                       Auto-detected from text when not supplied.
        output       : Path for the output .wav file.

        Returns
        -------
        str : path to the generated audio file.
        """
        print("\n" + "─" * 50)
        if voice_sample:
            print("🎙  Mode: VOICE CLONING")
            return self.speak_cloned(text, voice_sample, language, output)
        else:
            print("🔊  Mode: DEFAULT VOICE")
            return self.speak_default(text, language, output)

    # ── utility ───────────────────────────────────────────────────────────────

    def list_voices(self):
        """Print all available default Edge-TTS voices."""
        print("\n" + "═" * 52)
        print(f"  {'CODE':<5}  {'LANGUAGE':<12}  VOICE")
        print("─" * 52)
        for code, voice in EDGE_VOICES.items():
            name = LANG_NAMES.get(code, "")
            print(f"  {code:<5}  {name:<12}  {voice}")
        print("═" * 52)


# ─────────────────────────────────────────────────────────────────────────────
# DEMO FUNCTIONS
# ─────────────────────────────────────────────────────────────────────────────

OUTPUT_DIR = Path.cwd()


def _find_audio_files() -> list:
    """Scan common locations for uploaded audio files."""
    search_dirs = [Path.cwd(), Path("/mnt/user-data/uploads")]
    exts = ["*.mp3", "*.wav", "*.m4a", "*.ogg", "*.flac"]
    found = []
    for d in search_dirs:
        if d.exists():
            for ext in exts:
                found.extend(d.glob(ext))
    return found


def demo_default_voices():
    print("\n" + "═" * 52)
    print("DEMO 1 — Default Voices (5 Indian Languages)")
    print("═" * 52)
    tts = IndianVoiceTTS()
    samples = [
        ("hi", "नमस्ते, आप कैसे हैं? मुझे आपसे मिलकर खुशी हुई।"),
        ("ta", "வணக்கம், நீங்கள் எப்படி இருக்கிறீர்கள்?"),
        ("te", "నమస్కారం, మీరు ఎలా ఉన్నారు?"),
        ("kn", "ನಮಸ್ಕಾರ, ನೀವು ಹೇಗಿದ್ದೀರಿ?"),
        ("bn", "নমস্কার, আপনি কেমন আছেন?"),
    ]
    for lang, text in samples:
        out = str(OUTPUT_DIR / f"default_{lang}.wav")
        try:
            tts.speak(text, language=lang, output=out)
        except Exception as e:
            print(f"  ⚠  {LANG_NAMES[lang]}: {e}")
    print("\n✅ Demo 1 complete")


def demo_voice_cloning():
    print("\n" + "═" * 52)
    print("DEMO 2 — Voice Cloning")
    print("═" * 52)
    found = _find_audio_files()
    if not found:
        print("\n  ℹ  No audio file found.")
        print("  👉 Place a 5–10 s MP3/WAV recording in the same folder")
        print("     as this script, then run Demo 2 again.")
        return

    print(f"\n  Found {len(found)} audio file(s):")
    for i, f in enumerate(found, 1):
        print(f"    {i}. {f.name}")

    voice_sample = str(found[0])
    print(f"\n  Using: {found[0].name}")

    tts  = IndianVoiceTTS()
    text = ("नमस्ते, यह वॉइस क्लोनिंग का प्रदर्शन है। "
            "आपकी आवाज़ का उपयोग करके यह वाक्य बोला जा रहा है।")
    out  = str(OUTPUT_DIR / "cloned_hindi.wav")
    tts.speak(text, voice_sample=voice_sample, language="hi", output=out)
    print("\n✅ Demo 2 complete")


def demo_auto_detect():
    print("\n" + "═" * 52)
    print("DEMO 3 — Auto Language Detection")
    print("═" * 52)
    tts = IndianVoiceTTS()
    samples = [
        ("नमस्ते दोस्तों, कैसे हो सब?",    "auto_hi.wav"),
        ("வணக்கம் நண்பர்களே!",             "auto_ta.wav"),
        ("Hello! How are you doing today?", "auto_en.wav"),
    ]
    for text, fname in samples:
        out = str(OUTPUT_DIR / fname)
        try:
            tts.speak(text, output=out)
        except Exception as e:
            print(f"  ⚠  {e}")
    print("\n✅ Demo 3 complete")


def interactive_mode():
    print("\n" + "═" * 52)
    print("INTERACTIVE MODE  (blank input to quit)")
    print("═" * 52)

    tts     = IndianVoiceTTS()
    counter = 1

    while True:
        print()
        text = input("Enter text (any Indian language): ").strip()
        if not text:
            print("Exiting.")
            break

        clone = input("Clone a voice? (y/N): ").strip().lower() == "y"
        voice_sample = None

        if clone:
            found = _find_audio_files()
            if found:
                print("Audio files found:")
                for i, f in enumerate(found, 1):
                    print(f"  {i}. {f.name}")
                try:
                    idx = int(input(f"Choose (1–{len(found)}): ")) - 1
                    voice_sample = str(found[idx])
                except (ValueError, IndexError):
                    print("Invalid — using default voice.")
            else:
                print("No audio files found — using default voice.")

        out = str(OUTPUT_DIR / f"interactive_{counter}.wav")
        tts.speak(text, voice_sample=voice_sample, output=out)
        counter += 1


# ─────────────────────────────────────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────────────────────────────────────

def main():
    print("""
╔═══════════════════════════════════════════════════╗
║              INDIAN VOICE TTS                     ║
║   Text-to-Speech  •  Voice Cloning               ║
║   100% Free & Open Source  •  No gated models    ║
╠═══════════════════════════════════════════════════╣
║  Languages : Hindi · Tamil · Telugu · Kannada    ║
║              Malayalam · Bengali · Marathi       ║
║              Gujarati · Punjabi · Urdu · English ║
╠═══════════════════════════════════════════════════╣
║  Default voice  →  edge-tts  (free cloud)        ║
║  Voice cloning  →  Coqui XTTS v2  (local, free)  ║
╚═══════════════════════════════════════════════════╝
    """)

    print("🔧 Checking core dependencies…")
    ensure_deps(voice_cloning=False)
    print("  ✅ Ready\n")

    IndianVoiceTTS().list_voices()

    print("""
  1.  Default voices demo
  2.  Voice cloning demo   (place an audio file next to this script)
  3.  Auto language detection demo
  4.  Interactive mode
  5.  Run all demos
  0.  Exit
    """)

    choice = input("Choose (0–5): ").strip()

    try:
        if   choice == "1": demo_default_voices()
        elif choice == "2": demo_voice_cloning()
        elif choice == "3": demo_auto_detect()
        elif choice == "4": interactive_mode()
        elif choice == "5":
            demo_default_voices()
            demo_voice_cloning()
            demo_auto_detect()
        elif choice == "0":
            print("Goodbye!")
            return
        else:
            print("Invalid choice.")
            return

        print(f"\n🎉 Done! Audio files saved in: {OUTPUT_DIR}")

    except KeyboardInterrupt:
        print("\n\nInterrupted.")
    except Exception as e:
        import traceback
        print(f"\n❌ Error: {e}")
        traceback.print_exc()


if __name__ == "__main__":
    tts = IndianVoiceTTS()

    # Default voice (internet needed)
    tts.speak("Born into a wealthy family in Pretoria, South Africa, Musk emigrated in 1989 to Canada; he has Canadian citizenship since his mother was born there. He received bachelor's degrees in 1997 from the University of Pennsylvania before moving to California to pursue business ventures. In 1995, Musk co-founded the software company Zip2. Following its sale in 1999, he co-founded X.com, an online payment company that later merged to form PayPal, which was acquired by eBay in 2002. Musk also became an American citizen in 2002.", output="hello.wav")
    #main()