#!/usr/bin/env python3
"""
voice_to_text.py
================
Consolidated asynchronous Voice-to-Text (Automatic Speech Recognition) module
providing classes for each Whisper backend and chunked processing workflow.

Note on Scope
-------------
Whisper supports:
- ``task="transcribe"``: speech-to-text in the original spoken language.
- ``task="translate"``: speech-to-text translated **only into English**.
For translating transcripts into Indian or other non-English languages, pass
the transcribed text to ``utils.lang_translate``.

Classes Included
----------------
1. ``FasterWhisperASR`` (RECOMMENDED / BEST OVERALL)
   - Purpose: High-speed CTranslate2-based Whisper inference with automatic
     CUDA (``float16``) -> CPU (``int8``) fallback and offline cache fallback.
     Loads 16 kHz PCM audio directly via stdlib ``wave`` / ``ffmpeg`` + ``numpy``
     to avoid PyAV ``metadata_errors`` compatibility issues.
   - Best when: Running ``pipeline_flow.py`` on CPU or GPU; ~3-4x faster and
     uses significantly less RAM/VRAM than ``openai-whisper``.
   - Libraries required: ``pip install faster-whisper numpy`` (plus ``ffmpeg``).
   - Models downloaded automatically from HuggingFace Hub (``~/.cache/huggingface/``):
       * ``Systran/faster-whisper-tiny``   (~75 MB)
       * ``Systran/faster-whisper-base``   (~145 MB)
       * ``Systran/faster-whisper-small``  (~480 MB, default)
       * ``Systran/faster-whisper-medium`` (~1.5 GB)
       * ``Systran/faster-whisper-large-v3`` (~3.0 GB)

2. ``OpenAIWhisperASR`` (REFERENCE PYTORCH FALLBACK)
   - Purpose: Official OpenAI PyTorch Whisper implementation.
   - Best when: ``faster-whisper`` / CTranslate2 is unavailable or you need
     exact reference PyTorch Whisper behavior.
   - Libraries required: ``pip install openai-whisper torch`` (plus ``ffmpeg``).
   - Models downloaded automatically into ``~/.cache/whisper/``:
       * ``tiny.pt`` (~72 MB), ``base.pt`` (~139 MB), ``small.pt`` (~461 MB),
         ``medium.pt`` (~1.42 GB), ``large-v3.pt`` (~2.87 GB).

3. ``ChunkedWhisperASR`` (LONG-AUDIO CHUNKED / WINDOWED / RANGE TRANSCRIPTION)
   - Purpose: Splits long media files into fixed windows or user-specified
     ``(start_sec, end_sec)`` ranges with ``pydub`` and transcribes each slice
     via ``FasterWhisperASR`` (preferred) or ``OpenAIWhisperASR`` (fallback).
   - Best when: Processing very long recordings in bounded chunks or extracting
     transcripts only for specific time intervals with per-chunk language tags.
   - Libraries required: ``pip install pydub`` plus either ``faster-whisper``
     or ``openai-whisper`` (and ``ffmpeg``).
"""

from __future__ import annotations

import asyncio
import logging
import os
import shutil
import subprocess
import tempfile
import time
import wave
from collections import Counter
from typing import Any, Dict, Iterable, List, Optional, Tuple

import numpy as np

logger = logging.getLogger(__name__)


def load_audio_waveform_16k(audio_path: str) -> np.ndarray:
    """
    Load audio as a mono 16 kHz float32 NumPy waveform in [-1.0, 1.0].

    Reads standard 16 kHz mono 16-bit PCM WAV directly via ``wave`` and falls
    back to ``ffmpeg`` resampling for any other format/sample rate, bypassing
    PyAV ``av.open(..., metadata_errors="ignore")`` incompatibilities.
    """
    try:
        with wave.open(audio_path, "rb") as wf:
            if wf.getnchannels() == 1 and wf.getsampwidth() == 2 and wf.getframerate() == 16000:
                pcm = wf.readframes(wf.getnframes())
                return np.frombuffer(pcm, dtype=np.int16).astype(np.float32) / 32768.0
    except Exception:
        pass

    proc = subprocess.run(
        [
            "ffmpeg", "-v", "error",
            "-i", audio_path,
            "-vn",
            "-ac", "1",
            "-ar", "16000",
            "-f", "s16le",
            "-",
        ],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        check=True,
    )
    return np.frombuffer(proc.stdout, dtype=np.int16).astype(np.float32) / 32768.0


class FasterWhisperASR:
    """
    Recommended ASR backend powered by ``faster-whisper`` (CTranslate2).

    Libraries: ``faster-whisper``, ``numpy`` (and ``ffmpeg`` binary for non-WAV inputs).
    Model: ``Systran/faster-whisper-<model_size>`` (default ``"small"``, ~480 MB).
    """

    def __init__(self, model_size: str = "small", device: Optional[str] = None) -> None:
        self.model_size = model_size
        self.device = device
        self._models: Dict[str, Any] = {}

    def _load_model(self, device: str) -> Any:
        if device in self._models:
            return self._models[device]

        from faster_whisper import WhisperModel

        compute_type = "float16" if device == "cuda" else "int8"
        try:
            model = WhisperModel(self.model_size, device=device, compute_type=compute_type)
        except Exception:
            model = WhisperModel(
                self.model_size,
                device=device,
                compute_type=compute_type,
                local_files_only=True,
            )
        self._models[device] = model
        return model

    async def transcribe(
        self,
        audio_path: str,
        *,
        language: Optional[str] = None,
        task: str = "transcribe",
        beam_size: int = 5,
    ) -> Tuple[List[Dict[str, Any]], str]:
        """Transcribe (or speech-to-English translate) audio asynchronously."""
        audio_input = await asyncio.to_thread(load_audio_waveform_16k, audio_path)
        devices = [self.device] if self.device else ["cuda", "cpu"]

        last_err: Optional[Exception] = None
        for dev in devices:
            try:
                logger.info("Attempting faster-whisper (%s) on device='%s'...", self.model_size, dev)

                def _run() -> Tuple[List[Dict[str, Any]], str]:
                    model = self._load_model(dev)
                    kwargs: Dict[str, Any] = {"beam_size": beam_size, "task": task}
                    if language:
                        kwargs["language"] = language
                    segments_gen, info = model.transcribe(audio_input, **kwargs)
                    segments: List[Dict[str, Any]] = []
                    for seg in segments_gen:
                        text = seg.text.strip()
                        if text:
                            segments.append({
                                "start": float(seg.start),
                                "end": float(seg.end),
                                "text": text,
                            })
                    return segments, (info.language or "hi")

                segments, detected_lang = await asyncio.to_thread(_run)
                logger.info(
                    "Transcribed %d segments on %s. Detected language: %s",
                    len(segments), dev.upper(), detected_lang,
                )
                return segments, detected_lang
            except Exception as exc:
                last_err = exc
                logger.warning("faster-whisper on %s failed: %s", dev, exc)

        if last_err is not None:
            raise last_err
        raise RuntimeError("No devices configured for FasterWhisperASR")

    async def transcribe_to_english(
        self,
        audio_path: str,
        *,
        language: Optional[str] = None,
        beam_size: int = 5,
    ) -> Tuple[List[Dict[str, Any]], str]:
        """Translate spoken audio directly into English text using Whisper."""
        return await self.transcribe(
            audio_path,
            language=language,
            task="translate",
            beam_size=beam_size,
        )


class OpenAIWhisperASR:
    """
    Reference PyTorch Whisper ASR backend powered by ``openai-whisper``.

    Libraries: ``openai-whisper``, ``torch`` (and ``ffmpeg`` binary).
    Model: ``~/.cache/whisper/<model_size>.pt`` (default ``"small"``, ~461 MB).
    """

    def __init__(self, model_size: str = "small", device: Optional[str] = None) -> None:
        self.model_size = model_size
        self.device = device
        self._models: Dict[str, Any] = {}

    def _load_model(self, device: str) -> Any:
        if device in self._models:
            return self._models[device]
        import whisper

        if not hasattr(whisper, "load_model"):
            raise RuntimeError("Installed 'whisper' package is not openai-whisper (missing load_model).")
        model = whisper.load_model(self.model_size, device=device)
        self._models[device] = model
        return model

    async def transcribe(
        self,
        audio_path: str,
        *,
        language: Optional[str] = None,
        task: str = "transcribe",
    ) -> Tuple[List[Dict[str, Any]], str]:
        """Transcribe (or speech-to-English translate) audio asynchronously."""
        devices = [self.device] if self.device else ["cuda", "cpu"]

        last_err: Optional[Exception] = None
        for dev in devices:
            try:
                logger.info("Attempting openai-whisper (%s) on device='%s'...", self.model_size, dev)

                def _run() -> Tuple[List[Dict[str, Any]], str]:
                    model = self._load_model(dev)
                    kwargs: Dict[str, Any] = {"task": task, "fp16": dev == "cuda"}
                    if language:
                        kwargs["language"] = language
                    res = model.transcribe(audio_path, **kwargs)
                    detected_lang = res.get("language", "hi")
                    segments: List[Dict[str, Any]] = []
                    for seg in res.get("segments", []):
                        text = seg.get("text", "").strip()
                        if text:
                            segments.append({
                                "start": float(seg.get("start", 0.0)),
                                "end": float(seg.get("end", 0.0)),
                                "text": text,
                            })
                    return segments, detected_lang

                segments, detected_lang = await asyncio.to_thread(_run)
                logger.info(
                    "Transcribed %d segments on %s. Detected language: %s",
                    len(segments), dev.upper(), detected_lang,
                )
                return segments, detected_lang
            except Exception as exc:
                last_err = exc
                logger.warning("openai-whisper on %s failed: %s", dev, exc)

        if last_err is not None:
            raise last_err
        raise RuntimeError("No devices configured for OpenAIWhisperASR")


class ChunkedWhisperASR:
    """
    Chunked, windowed, and time-range Whisper ASR processor using ``pydub``.

    Consolidates chunk/window/range helpers from the legacy ``whisper_util.py``
    module while delegating actual transcription to ``FasterWhisperASR`` (default)
    or ``OpenAIWhisperASR`` (fallback).

    Libraries: ``pydub``, plus ``faster-whisper`` or ``openai-whisper`` (and ``ffmpeg``).
    """

    def __init__(self, model_name: str = "small", device: Optional[str] = None) -> None:
        self.model_name = model_name
        self.device = device
        self._asr: Optional[Any] = None

    def _get_asr(self) -> Any:
        if self._asr is not None:
            return self._asr
        try:
            import faster_whisper  # noqa: F401
            self._asr = FasterWhisperASR(model_size=self.model_name, device=self.device)
            return self._asr
        except ImportError:
            pass
        self._asr = OpenAIWhisperASR(model_size=self.model_name, device=self.device)
        return self._asr

    @staticmethod
    def _require_pydub() -> Any:
        from pydub import AudioSegment
        return AudioSegment

    async def split_to_chunks(
        self, input_path: str, chunk_length_sec: int = 30
    ) -> List[Tuple[float, float, str]]:
        """Split media into fixed-duration mono 16 kHz WAV chunk files."""
        AudioSegment = self._require_pydub()

        def _split() -> List[Tuple[float, float, str]]:
            t0 = time.perf_counter()
            tmpdir = tempfile.mkdtemp(prefix="whisper_work_")
            working_wav = os.path.join(tmpdir, "input_converted.wav")
            audio = AudioSegment.from_file(input_path).set_channels(1).set_frame_rate(16000)
            audio.export(working_wav, format="wav")

            duration_ms = len(audio)
            if duration_ms == 0:
                return []

            chunk_ms = chunk_length_sec * 1000
            chunks: List[Tuple[float, float, str]] = []
            for idx, start_ms in enumerate(range(0, duration_ms, chunk_ms)):
                end_ms = min(start_ms + chunk_ms, duration_ms)
                chunk_path = os.path.join(tmpdir, f"chunk_{idx}.wav")
                audio[start_ms:end_ms].export(chunk_path, format="wav")
                chunks.append((start_ms / 1000.0, end_ms / 1000.0, chunk_path))
            logger.info("Created %d chunks in %.2fs", len(chunks), time.perf_counter() - t0)
            return chunks

        return await asyncio.to_thread(_split)

    async def _transcribe_slice(self, path: str, task: str = "transcribe") -> Dict[str, str]:
        asr = self._get_asr()
        segments, lang = await asr.transcribe(path, task=task)
        text = " ".join(seg["text"] for seg in segments if seg.get("text")).strip()
        return {"lang": lang or "unknown", "text": text}

    async def analyze_file(
        self,
        input_path: str,
        chunk_length_sec: int = 30,
        cleanup: bool = True,
        merge_adjacent_same_lang: bool = False,
        task: str = "transcribe",
    ) -> List[Dict[str, Any]]:
        """Split ``input_path`` into chunks and transcribe each chunk sequentially."""
        chunks = await self.split_to_chunks(input_path, chunk_length_sec=chunk_length_sec)
        if not chunks:
            return []

        results: List[Dict[str, Any]] = []
        tmpdir = os.path.dirname(chunks[0][2])
        try:
            for start, end, path in chunks:
                info = await self._transcribe_slice(path, task=task)
                results.append({
                    "start_time": round(start, 3),
                    "end_time": round(end, 3),
                    "lang": info["lang"],
                    "text": info["text"],
                })
        finally:
            if cleanup:
                shutil.rmtree(tmpdir, ignore_errors=True)

        if merge_adjacent_same_lang and results:
            merged = [results[0]]
            for entry in results[1:]:
                if entry["lang"] == merged[-1]["lang"] and entry["lang"] != "unknown":
                    merged[-1]["end_time"] = entry["end_time"]
                    if entry["text"]:
                        merged[-1]["text"] = f"{merged[-1]['text']} {entry['text']}".strip()
                else:
                    merged.append(entry)
            return merged

        return results

    async def transcribe_chunks_by_window(
        self,
        input_path: str,
        window_sec: int = 30,
        cleanup: bool = True,
        task: str = "transcribe",
    ) -> List[Dict[str, Any]]:
        """Transcribe consecutive non-overlapping windows of ``window_sec`` seconds."""
        return await self.analyze_file(
            input_path,
            chunk_length_sec=window_sec,
            cleanup=cleanup,
            merge_adjacent_same_lang=False,
            task=task,
        )

    async def transcribe_given_ranges(
        self,
        input_path: str,
        ranges: Iterable[Dict[str, Any]],
        chunk_length_sec: int = 10,
        cleanup: bool = True,
        task: str = "transcribe",
    ) -> List[Dict[str, Any]]:
        """Transcribe specific ``{"start_time": ..., "end_time": ...}`` ranges."""
        AudioSegment = self._require_pydub()
        tmpdir = await asyncio.to_thread(tempfile.mkdtemp, prefix="whisper_ranges_")

        def _prepare() -> Tuple[Any, float]:
            working_wav = os.path.join(tmpdir, "input_converted.wav")
            audio = AudioSegment.from_file(input_path).set_channels(1).set_frame_rate(16000)
            audio.export(working_wav, format="wav")
            return audio, len(audio) / 1000.0

        results: List[Dict[str, Any]] = []
        try:
            audio, total_sec = await asyncio.to_thread(_prepare)
            for idx, r in enumerate(ranges):
                s = max(0.0, float(r.get("start_time", 0.0)))
                e = min(total_sec, float(r.get("end_time", total_sec)))
                if e <= s:
                    results.append({"start_time": round(s, 3), "end_time": round(e, 3), "lang": "unknown", "text": ""})
                    continue

                piece_langs: List[str] = []
                piece_texts: List[str] = []
                cur = s
                sub_idx = 0
                while cur < e:
                    nxt = min(cur + chunk_length_sec, e)
                    seg_path = os.path.join(tmpdir, f"range_{idx}_{sub_idx}.wav")
                    await asyncio.to_thread(
                        audio[int(cur * 1000):int(nxt * 1000)].export, seg_path, format="wav"
                    )
                    info = await self._transcribe_slice(seg_path, task=task)
                    if info["lang"] != "unknown":
                        piece_langs.append(info["lang"])
                    if info["text"]:
                        piece_texts.append(info["text"])
                    cur = nxt
                    sub_idx += 1

                lang = Counter(piece_langs).most_common(1)[0][0] if piece_langs else "unknown"
                results.append({
                    "start_time": round(s, 3),
                    "end_time": round(e, 3),
                    "lang": lang,
                    "text": " ".join(piece_texts).strip(),
                })
        finally:
            if cleanup:
                shutil.rmtree(tmpdir, ignore_errors=True)

        return results


__all__ = [
    "FasterWhisperASR",
    "OpenAIWhisperASR",
    "ChunkedWhisperASR",
    "load_audio_waveform_16k",
]


async def _main() -> None:
    import sys

    if len(sys.argv) < 2:
        print("Usage: python -m utils.voice_to_text <audio_or_video_path> [model_size]")
        return

    media_path = sys.argv[1]
    model_size = sys.argv[2] if len(sys.argv) > 2 else "small"
    asr = FasterWhisperASR(model_size=model_size)
    segments, lang = await asr.transcribe(media_path)
    print(f"Detected language: {lang}, segments: {len(segments)}")
    for seg in segments[:5]:
        print(f"  [{seg['start']:.2f}s -> {seg['end']:.2f}s] {seg['text']}")


if __name__ == "__main__":
    asyncio.run(_main())
