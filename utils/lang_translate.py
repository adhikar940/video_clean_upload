#!/usr/bin/env python3
"""
lang_translate.py
=================
Consolidated asynchronous text translation module providing classes for offline
Meta NLLB-200 neural translation and online Google Translate fallbacks, plus
script/English detection helpers used by OCR chapter generation.

Classes & Best-Choice Guide
---------------------------
1. ``NLLBTranslator`` (BEST FOR OFFLINE / PRIVATE / RATE-LIMIT-FREE TRANSLATION)
   - Purpose: Local Meta NLLB-200 seq2seq translation across 13 Indian languages
     and English. Loads directly from ``./nllb_model`` when present, otherwise
     downloads ``facebook/nllb-200-distilled-600M`` on first run and caches it.
   - Best when: You want 100% offline execution, consistent privacy, and no
     external HTTP throttling (note: ``./nllb_model`` ~2.4 GB is already cached
     in this repository).
   - Libraries required: ``pip install transformers torch sentencepiece``.
   - Model sizes available:
       * ``facebook/nllb-200-distilled-54M``  (~218 MB, fastest, lower quality)
       * ``facebook/nllb-200-distilled-600M`` (~2.4 GB, default balanced choice)
       * ``facebook/nllb-200-distilled-1.3B`` (~5.5 GB, higher quality)
       * ``facebook/nllb-200-3.3B``           (~13 GB, highest quality, heavy)

2. ``GoogleWebTranslator`` (BEST FOR LIGHTWEIGHT / NO-GPU / ZERO-DOWNLOAD SETUP)
   - Purpose: Uses ``deep_translator.GoogleTranslator`` (free web backend, no
     API key).
   - Best when: ``torch`` / ``transformers`` are not installed or you want fast
     translations without loading multi-GB neural models into RAM/VRAM.
   - Libraries required: ``pip install deep-translator`` (no model download;
     requires internet).

3. ``NLLBSegmentTranslator`` (BATCH SEGMENT LIST TRANSLATOR)
   - Purpose: Translates lists of ``{"start_time", "end_time", "lang", "text"}``
     ASR segment dicts into multiple target languages at once using HuggingFace
     ``transformers`` (default ``facebook/nllb-200-1.3B``).
   - Best when: Batch-translating exported ASR JSON segment arrays offline.
   - Libraries required: ``pip install transformers torch sentencepiece``.

4. ``GoogletransTranslator`` (LEGACY ONLINE FALLBACK)
   - Purpose: Wrapper around ``googletrans.Translator``.
   - Best when: Used only as a last-resort fallback if neither ``NLLBTranslator``
     nor ``GoogleWebTranslator`` is available.
   - Libraries required: ``pip install googletrans==4.0.0-rc1`` (no model download;
     requires internet).
"""

from __future__ import annotations

import asyncio
import logging
import os
import re
from collections import defaultdict
from importlib import import_module
from typing import Any, Dict, Iterable, List, Optional

logger = logging.getLogger(__name__)

MODEL_DIR = "./nllb_model"
MODEL_NAME = "facebook/nllb-200-distilled-600M"

INDIAN_LANGUAGES: Dict[str, str] = {
    "Hindi": "hin_Deva",
    "English": "eng_Latn",
    "Bengali": "ben_Beng",
    "Marathi": "mar_Deva",
    "Telugu": "tel_Telu",
    "Tamil": "tam_Taml",
    "Gujarati": "guj_Gujr",
    "Urdu": "urd_Arab",
    "Kannada": "kan_Knda",
    "Odia": "ory_Orya",
    "Malayalam": "mal_Mlym",
    "Punjabi": "pan_Guru",
    "Assamese": "asm_Beng",
}

ISO_TO_NLLB: Dict[str, str] = {
    "en": "eng_Latn",
    "hi": "hin_Deva",
    "bn": "ben_Beng",
    "mr": "mar_Deva",
    "te": "tel_Telu",
    "ta": "tam_Taml",
    "gu": "guj_Gujr",
    "ur": "urd_Arab",
    "kn": "kan_Knda",
    "or": "ory_Orya",
    "ml": "mal_Mlym",
    "pa": "pan_Guru",
    "as": "asm_Beng",
}

ISO_TO_NAME: Dict[str, str] = {
    "en": "English",
    "hi": "Hindi",
    "bn": "Bengali",
    "mr": "Marathi",
    "te": "Telugu",
    "ta": "Tamil",
    "gu": "Gujarati",
    "ur": "Urdu",
    "kn": "Kannada",
    "or": "Odia",
    "ml": "Malayalam",
    "pa": "Punjabi",
    "as": "Assamese",
}

NAME_TO_ISO: Dict[str, str] = {name.lower(): iso for iso, name in ISO_TO_NAME.items()}


def is_english_text(text: str) -> bool:
    """Check if text is English (contains Latin letters, is ASCII, and has no Devanagari script)."""
    if not text or not str(text).strip():
        return False
    cleaned = str(text).strip()
    if re.search(r"[\u0900-\u097F]", cleaned) or not cleaned.isascii():
        return False
    return bool(re.search(r"[a-zA-Z]", cleaned))


def _resolve_nllb_code(lang: str) -> str:
    """Resolve either an ISO-639-1 code ('hi') or language name ('Hindi') to an NLLB tag."""
    key = lang.strip()
    if key in INDIAN_LANGUAGES:
        return INDIAN_LANGUAGES[key]
    low = key.lower()
    if low in ISO_TO_NLLB:
        return ISO_TO_NLLB[low]
    for name, code in INDIAN_LANGUAGES.items():
        if name.lower() == low:
            return code
    if "_" in key:
        return key
    raise ValueError(f"Unsupported language for NLLB translation: {lang!r}")


def _resolve_iso_code(lang: str) -> str:
    """Resolve either a language name ('Hindi') or ISO code ('hi') to 2-letter ISO code."""
    low = lang.strip().lower()
    if low in ISO_TO_NLLB:
        return low
    if low in NAME_TO_ISO:
        return NAME_TO_ISO[low]
    return low


class NLLBTranslator:
    """
    Offline Meta NLLB-200 translator (default: ``facebook/nllb-200-distilled-600M``).

    Libraries: ``transformers``, ``torch``, ``sentencepiece``.
    Model: ``./nllb_model`` if saved locally (~2.4 GB), else downloaded from
    ``facebook/nllb-200-distilled-600M``.
    """

    def __init__(self, model_dir: str = MODEL_DIR, model_name: str = MODEL_NAME) -> None:
        self.model_dir = model_dir
        self.model_name = model_name
        self.device = "cpu"
        self.tokenizer: Any = None
        self.model: Any = None

    def _ensure_initialized(self) -> None:
        if self.model is not None and self.tokenizer is not None:
            return

        try:
            import torch
            self.device = "cuda" if torch.cuda.is_available() else "cpu"
        except ImportError:
            self.device = "cpu"

        try:
            from transformers import AutoModelForSeq2SeqLM, AutoTokenizer
        except ImportError as exc:
            raise RuntimeError(
                "transformers is required for NLLBTranslator. Install with: pip install transformers torch sentencepiece"
            ) from exc

        if os.path.exists(self.model_dir) and os.path.exists(os.path.join(self.model_dir, "config.json")):
            logger.info("Loading NLLB model from local directory (offline): %s", self.model_dir)
            self.tokenizer = AutoTokenizer.from_pretrained(
                self.model_dir,
                local_files_only=True,
                src_lang="eng_Latn",
            )
            self.model = AutoModelForSeq2SeqLM.from_pretrained(
                self.model_dir,
                local_files_only=True,
            )
        else:
            logger.info("Downloading NLLB model '%s'...", self.model_name)
            self.tokenizer = AutoTokenizer.from_pretrained(self.model_name, src_lang="eng_Latn")
            self.model = AutoModelForSeq2SeqLM.from_pretrained(self.model_name)
            os.makedirs(self.model_dir, exist_ok=True)
            self.tokenizer.save_pretrained(self.model_dir)
            self.model.save_pretrained(self.model_dir)

        self.model = self.model.to(self.device)

    def _get_lang_id(self, lang_code: str) -> int:
        try:
            tok_id = self.tokenizer.convert_tokens_to_ids(lang_code)
            if isinstance(tok_id, int) and tok_id >= 0:
                return tok_id
        except Exception:
            pass
        try:
            return int(self.tokenizer.lang_code_to_id[lang_code])
        except Exception:
            pass
        encoded = self.tokenizer.encode(lang_code, add_special_tokens=False)
        if encoded:
            return int(encoded[0])
        raise ValueError(f"Could not resolve NLLB language token ID for {lang_code}")

    async def translate(self, text: str, src_lang: str, tgt_lang: str) -> str:
        """Translate a single text string asynchronously via NLLB-200."""
        if not text or not text.strip():
            return ""
        src_code = _resolve_nllb_code(src_lang)
        tgt_code = _resolve_nllb_code(tgt_lang)
        if src_code == tgt_code:
            return text

        def _run() -> str:
            self._ensure_initialized()
            self.tokenizer.src_lang = src_code
            inputs = self.tokenizer(text, return_tensors="pt").to(self.device)
            tgt_lang_id = self._get_lang_id(tgt_code)
            translated_tokens = self.model.generate(
                **inputs,
                forced_bos_token_id=tgt_lang_id,
                max_length=512,
                num_beams=5,
                early_stopping=True,
            )
            return self.tokenizer.batch_decode(translated_tokens, skip_special_tokens=True)[0]

        return await asyncio.to_thread(_run)

    async def batch_translate(self, texts: List[str], src_lang: str, tgt_lang: str) -> List[str]:
        """Translate a list of text strings asynchronously via NLLB-200."""
        if not texts:
            return []
        src_code = _resolve_nllb_code(src_lang)
        tgt_code = _resolve_nllb_code(tgt_lang)
        if src_code == tgt_code:
            return list(texts)

        def _run() -> List[str]:
            self._ensure_initialized()
            self.tokenizer.src_lang = src_code
            inputs = self.tokenizer(texts, return_tensors="pt", padding=True, truncation=True).to(self.device)
            tgt_lang_id = self._get_lang_id(tgt_code)
            translated_tokens = self.model.generate(
                **inputs,
                forced_bos_token_id=tgt_lang_id,
                max_length=512,
                num_beams=5,
            )
            return self.tokenizer.batch_decode(translated_tokens, skip_special_tokens=True)

        return await asyncio.to_thread(_run)


class NLLBSegmentTranslator:
    """
    Batch segment translator built on HuggingFace ``transformers`` (default: ``facebook/nllb-200-1.3B``).

    Libraries: ``transformers``, ``torch``, ``sentencepiece``.
    Model: ``facebook/nllb-200-1.3B`` (~5.5 GB) or configurable ``model_name``.
    """

    DEFAULT_TARGETS = ["en", "hi", "bn", "mr", "te", "ta", "gu", "ur", "kn", "or", "ml", "pa", "as"]

    def __init__(self, model_name: str = "facebook/nllb-200-1.3B", device: str = "cpu") -> None:
        self.model_name = model_name
        self.device = device
        self._model_cache: Dict[tuple[str, str, str], Optional[Dict[str, Any]]] = {}

    @staticmethod
    def _batch(iterable: Iterable[Any], n: int = 8):
        it = iter(iterable)
        while True:
            batch = []
            try:
                for _ in range(n):
                    batch.append(next(it))
            except StopIteration:
                if batch:
                    yield batch
                break
            yield batch

    def _get_translator(self, model_id: str, src_iso: str, tgt_iso: str) -> Optional[Dict[str, Any]]:
        key = (model_id, src_iso, tgt_iso)
        if key in self._model_cache:
            return self._model_cache[key]

        from transformers import AutoModelForSeq2SeqLM, AutoTokenizer, pipeline

        device_index = 0 if self.device == "cuda" else -1
        for mode, task_name in (("pair", f"translation_{src_iso}_to_{tgt_iso}"), ("text2text", "text2text-generation")):
            try:
                pipe = pipeline(task_name, model=model_id, device=device_index)
                self._model_cache[key] = {"pipe": pipe, "mode": mode}
                return self._model_cache[key]
            except Exception:
                pass

        try:
            tokenizer = AutoTokenizer.from_pretrained(model_id, use_fast=True)
            model = AutoModelForSeq2SeqLM.from_pretrained(model_id)
            try:
                import torch
                if self.device == "cuda" and torch.cuda.is_available():
                    model = model.to("cuda")
            except Exception:
                pass
            self._model_cache[key] = {"pipe": (model, tokenizer), "mode": "hf_model"}
            return self._model_cache[key]
        except Exception as exc:
            logger.warning("Failed to load HF model '%s' for %s->%s: %s", model_id, src_iso, tgt_iso, exc)
            self._model_cache[key] = None
            return None

    async def translate_segments(
        self,
        translate_langs: Optional[List[str]] = None,
        segments: Iterable[Dict[str, Any]] = (),
        model_name: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Translate segment dicts into ``translate_langs``, adding ``<lang>_text`` keys."""
        try:
            import transformers  # noqa: F401
        except ImportError as exc:
            raise RuntimeError(
                "transformers not available. Install with: pip install transformers sentencepiece torch"
            ) from exc

        targets = list(dict.fromkeys(
            self.DEFAULT_TARGETS if translate_langs is None else [str(t).lower() for t in translate_langs]
        ))
        seg_list = [dict(s) for s in segments]
        for s in seg_list:
            s.setdefault("text", "")
        model_id = model_name or self.model_name

        def _run() -> Dict[str, Any]:
            groups: Dict[str, List[int]] = defaultdict(list)
            for idx, seg in enumerate(seg_list):
                groups[(seg.get("lang") or "").lower()].append(idx)

            for src_iso, indices in groups.items():
                for tgt_iso in targets:
                    tgt_key = f"{tgt_iso}_text"
                    if src_iso == tgt_iso:
                        for i in indices:
                            seg_list[i][tgt_key] = seg_list[i].get("text", "")
                        continue

                    entry = self._get_translator(model_id, src_iso, tgt_iso)
                    src_nllb = ISO_TO_NLLB.get(src_iso)
                    tgt_nllb = ISO_TO_NLLB.get(tgt_iso)
                    if entry is None or not src_nllb or not tgt_nllb:
                        for i in indices:
                            seg_list[i][tgt_key] = None
                        continue

                    if all(not seg_list[i].get("text") for i in indices):
                        for i in indices:
                            seg_list[i][tgt_key] = ""
                        continue

                    texts = [(i, seg_list[i].get("text", "")) for i in indices]
                    translated_by_idx: Dict[int, Optional[str]] = {}
                    for batch in self._batch(texts, n=8):
                        idxs = [t[0] for t in batch]
                        src_texts = [t[1] for t in batch]
                        try:
                            if entry["mode"] == "pair":
                                outputs = entry["pipe"](src_texts)
                                for j, out in enumerate(outputs):
                                    translated_by_idx[idxs[j]] = out.get("translation_text") if isinstance(out, dict) else str(out)
                            elif entry["mode"] == "text2text":
                                pipe = entry["pipe"]
                                try:
                                    outputs = pipe(src_texts, src_lang=src_nllb, tgt_lang=tgt_nllb)
                                except TypeError:
                                    outputs = pipe(src_texts)
                                for j, out in enumerate(outputs):
                                    translated_by_idx[idxs[j]] = out.get("generated_text") if isinstance(out, dict) else str(out)
                            else:
                                model, tokenizer = entry["pipe"]
                                inputs = tokenizer(src_texts, return_tensors="pt", padding=True, truncation=True)
                                try:
                                    import torch
                                    if self.device == "cuda" and torch.cuda.is_available():
                                        inputs = {k: v.to("cuda") for k, v in inputs.items()}
                                except Exception:
                                    pass
                                forced_bos = None
                                if hasattr(tokenizer, "lang_code_to_id") and tgt_nllb in tokenizer.lang_code_to_id:
                                    forced_bos = tokenizer.lang_code_to_id[tgt_nllb]
                                gen_kwargs: Dict[str, Any] = {"max_new_tokens": 256}
                                if forced_bos is not None:
                                    gen_kwargs["forced_bos_token_id"] = forced_bos
                                out_ids = model.generate(**inputs, **gen_kwargs)
                                dec = tokenizer.batch_decode(out_ids, skip_special_tokens=True)
                                for j, text_out in enumerate(dec):
                                    translated_by_idx[idxs[j]] = text_out
                        except Exception as exc:
                            logger.warning("Batch translation %s->%s failed: %s", src_iso, tgt_iso, exc)
                            for idx_j in idxs:
                                translated_by_idx[idx_j] = None

                    for i in indices:
                        seg_list[i][tgt_key] = translated_by_idx.get(i)

            return {"translate_lang": targets, "data": seg_list}

        return await asyncio.to_thread(_run)


class GoogleWebTranslator:
    """
    Lightweight online translator powered by ``deep_translator.GoogleTranslator``.

    Libraries: ``deep-translator`` (requires internet, zero local model downloads).
    """

    async def translate(self, text: str, src_lang: str, tgt_lang: str) -> str:
        """Translate text asynchronously using ``deep_translator.GoogleTranslator``."""
        if not text or not text.strip():
            return ""
        src_code = _resolve_iso_code(src_lang)
        tgt_code = _resolve_iso_code(tgt_lang)
        if src_code == tgt_code:
            return text

        from deep_translator import GoogleTranslator

        def _run() -> str:
            translated = GoogleTranslator(source=src_code, target=tgt_code).translate(text)
            return translated or text

        return await asyncio.to_thread(_run)

    async def batch_translate(self, texts: List[str], src_lang: str, tgt_lang: str) -> List[str]:
        """Translate a list of texts concurrently/sequentially via GoogleTranslator."""
        return [await self.translate(t, src_lang, tgt_lang) for t in texts]


class GoogletransTranslator:
    """
    Legacy online translator fallback powered by ``googletrans``.

    Libraries: ``googletrans==4.0.0-rc1`` (requires internet, no model download).
    """

    async def translate(self, text: str, src_lang: str, tgt_lang: str) -> str:
        """Translate text asynchronously using ``googletrans.Translator``."""
        if not text or not text.strip():
            return ""
        src_code = _resolve_iso_code(src_lang)
        tgt_code = _resolve_iso_code(tgt_lang)
        if src_code == tgt_code:
            return text

        def _run() -> str:
            translator = import_module("googletrans").Translator()
            res = translator.translate(text, src=src_code, dest=tgt_code)
            return res.text if res and res.text else text

        return await asyncio.to_thread(_run)


def save_to_html(results: List[Dict[str, str]], filename: str = "translations.html") -> str:
    """Save translation results into a standalone UTF-8 HTML report."""
    html_content = """<!DOCTYPE html>
<html>
<head>
    <meta charset="UTF-8">
    <title>Translation Results</title>
    <style>
        body { font-family: Arial, sans-serif; max-width: 1200px; margin: 50px auto; padding: 20px; background-color: #f5f5f5; }
        h1 { color: #333; text-align: center; }
        .translation-box { background: white; padding: 20px; margin: 15px 0; border-radius: 8px; box-shadow: 0 2px 4px rgba(0,0,0,0.1); }
        .lang-label { font-weight: bold; color: #2196F3; font-size: 14px; margin-bottom: 5px; }
        .text-content { font-size: 20px; line-height: 1.6; padding: 10px; border-left: 4px solid #2196F3; margin-top: 5px; }
        .english { background-color: #E3F2FD; }
        .indian-lang { background-color: #FFF9C4; }
    </style>
</head>
<body>
    <h1>🌐 Translation Results</h1>
"""
    for result in results:
        html_content += f"""
    <div class="translation-box">
        <div class="lang-label">{result['src_lang']} → {result['tgt_lang']}</div>
        <div class="text-content english"><strong>Source:</strong> {result['source']}</div>
        <div class="text-content indian-lang"><strong>Translation:</strong> {result['translation']}</div>
    </div>
"""
    html_content += "</body>\n</html>\n"
    with open(filename, "w", encoding="utf-8") as f:
        f.write(html_content)
    return os.path.abspath(filename)


__all__ = [
    "NLLBTranslator",
    "NLLBSegmentTranslator",
    "GoogleWebTranslator",
    "GoogletransTranslator",
    "INDIAN_LANGUAGES",
    "ISO_TO_NLLB",
    "ISO_TO_NAME",
    "NAME_TO_ISO",
    "is_english_text",
    "save_to_html",
]


async def _main() -> None:
    hindi_text = "नमस्ते, आप कैसे हैं?"
    translator = GoogleWebTranslator()
    for lang in ["English", "Tamil", "Bengali", "Telugu"]:
        translated = await translator.translate(hindi_text, "Hindi", lang)
        print(f"Hindi -> {lang}: {translated}")


if __name__ == "__main__":
    asyncio.run(_main())
