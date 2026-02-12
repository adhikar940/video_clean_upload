import logging
from typing import List, Dict, Optional, Iterable
from collections import defaultdict
import json
import argparse

logger = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")


def _batch(iterable, n=8):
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


def translate_segments(
    translate_langs: Optional[List[str]] = None,
    segments: Iterable[Dict] = (),
    model_name: Optional[str] = None,
    device: str = "cpu",
) -> Dict:
    """
    Translate given segments to one or more target languages using Meta NLLB-200.

    Parameters:
    - translate_langs: list of target ISO639-1 codes (e.g. ["en","hi"]). If None, defaults to:
        ['en','hi','bn','mr','te','ta','gu','ur','kn','or','ml','pa','as']
      These correspond to: English, Hindi, Bengali, Marathi, Telugu, Tamil, Gujarati,
      Urdu, Kannada, Odia, Malayalam, Punjabi, Assamese.
    - segments: iterable of dicts with keys: start_time, end_time, lang, text (extra keys ignored)
    - model_name: optional explicit HF model id (default: "facebook/nllb-200-1.3B")
    - device: "cpu" or "cuda" (pipeline device index will be set accordingly)

    Returns:
      {"translate_lang": <list of requested langs>, "data": [ ... segments with added '<lang>_text' keys ... ]}

    Notes:
    - Uses transformers pipeline (NLLB) and downloads models automatically if needed.
    - Install requirements: pip install transformers sentencepiece torch
    - NLLB expects language tags like 'eng_Latn' / 'hin_Deva'. We map common ISO639-1 codes to NLLB tags.
    """
    try:
        from transformers import pipeline
    except Exception as e:
        raise RuntimeError(
            "transformers not available. Install with: pip install transformers sentencepiece torch"
        ) from e

    # default target languages (ISO639-1 codes)
    DEFAULT_TARGETS = [
        "en", "hi", "bn", "mr", "te", "ta", "gu", "ur", "kn", "or", "ml", "pa", "as"
    ]

    # map ISO639-1 to NLLB codes (common scripts)
    ISO_TO_NLLB = {
        "en": "eng_Latn",
        "hi": "hin_Deva",
        "bn": "ben_Beng",
        "mr": "mar_Deva",
        "te": "tel_Telu",
        "ta": "tam_Taml",
        "gu": "guj_Gujr",
        "ur": "urd_Arab",
        "kn": "kan_Knda",
        "or": "ori_Orya",
        "ml": "mal_Mlym",
        "pa": "pan_Guru",
        "as": "asm_Beng",
    }

    # normalize target list
    if translate_langs is None:
        targets = DEFAULT_TARGETS
    else:
        targets = [str(t).lower() for t in translate_langs]

    # ensure targets are unique
    targets = list(dict.fromkeys(targets))

    # collect segments into list to preserve order and allow mapping
    seg_list = [dict(s) for s in segments]
    # ensure text key exists
    for s in seg_list:
        s.setdefault("text", "")

    # group indices by source language (ISO code normalized)
    groups = defaultdict(list)
    for idx, s in enumerate(seg_list):
        src = (s.get("lang") or "").lower()
        groups[src].append(idx)

    model_cache = {}
    device_index = 0 if device == "cuda" else -1

    # choose NLLB model
    model_id = model_name or "facebook/nllb-200-1.3B"

    def _get_translator(model_id: str, src_iso: str, tgt_iso: str):
        """Return cached translator dict: {'pipe': pipeline-or-model, 'mode': ...} or None."""
        key = (model_id, src_iso, tgt_iso)
        if key in model_cache:
            return model_cache[key]

        # first try pair-specific task name (transformers may require translation_xx_to_yy)
        try:
            task = f"translation_{src_iso}_to_{tgt_iso}"
            logger.info("Loading pair-specific pipeline '%s' for model '%s'", task, model_id)
            pipe = pipeline(task, model=model_id, device=device_index)
            model_cache[key] = {"pipe": pipe, "mode": "pair"}
            return model_cache[key]
        except Exception as e_pair:
            logger.debug("Pair-specific pipeline failed: %s", e_pair)

        # try the text2text-generation pipeline (works for many seq2seq models)
        try:
            logger.info("Loading 'text2text-generation' pipeline for model '%s'", model_id)
            pipe = pipeline("text2text-generation", model=model_id, device=device_index)
            model_cache[key] = {"pipe": pipe, "mode": "text2text"}
            return model_cache[key]
        except Exception as e_txt:
            logger.debug("text2text pipeline failed: %s", e_txt)

        # fallback: load model+tokenizer and use generation with forced_bos_token_id (NLLB)
        try:
            logger.info("Loading model+tokenizer for direct generation for model '%s'", model_id)
            from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
            tokenizer = AutoTokenizer.from_pretrained(model_id, use_fast=True)
            model = AutoModelForSeq2SeqLM.from_pretrained(model_id)
            # move model to device if needed
            try:
                import torch
                if device == "cuda" and torch.cuda.is_available():
                    model = model.to("cuda")
            except Exception:
                pass
            model_cache[key] = {"pipe": (model, tokenizer), "mode": "hf_model"}
            return model_cache[key]
        except Exception as e_hf:
            logger.warning(
                "Failed to load HF model/tokenizer fallback for %s->%s on model '%s': %s",
                src_iso, tgt_iso, model_id, e_hf
            )
            model_cache[key] = None
            return None

    for src_iso, indices in groups.items():
        # for each target language, prepare a per-target translated mapping
        for tgt_iso in targets:
            tgt_key = f"{tgt_iso}_text"

            # if target equals source, copy original text
            if src_iso == tgt_iso:
                for i in indices:
                    seg_list[i][tgt_key] = seg_list[i].get("text", "")
                continue

            # obtain translator for this src->tgt pair; if unavailable mark None
            trans_entry = _get_translator(model_id, src_iso, tgt_iso)
            if trans_entry is None:
                for i in indices:
                    seg_list[i][tgt_key] = None
                continue

            # source or target language unknown -> try to map to NLLB codes
            src_nllb = ISO_TO_NLLB.get(src_iso)
            tgt_nllb = ISO_TO_NLLB.get(tgt_iso)

            if not src_nllb or not tgt_nllb:
                logger.warning(
                    "NLLB mapping missing for src='%s' or tgt='%s'. Setting %s to None for affected segments.",
                    src_iso, tgt_iso, tgt_key
                )
                for i in indices:
                    seg_list[i][tgt_key] = None
                continue

            # if text empty for all indices, set empty strings
            if all(not seg_list[i].get("text") for i in indices):
                for i in indices:
                    seg_list[i][tgt_key] = ""
                continue

            # Prepare texts to translate (only those with non-empty text)
            texts = [(i, seg_list[i].get("text", "")) for i in indices]
            translated_by_index = {}

            for batch in _batch(texts, n=8):
                idxs = [t[0] for t in batch]
                src_texts = [t[1] for t in batch]
                try:
                    entry = trans_entry
                    if entry["mode"] == "pair":
                        outputs = entry["pipe"](src_texts)
                        for j, out in enumerate(outputs):
                            trans_t = out.get("translation_text") if isinstance(out, dict) else str(out)
                            translated_by_index[idxs[j]] = trans_t

                    elif entry["mode"] == "text2text":
                        # some pipelines accept src/tgt kwargs; try passing NLLB tags, else plain call
                        pipe = entry["pipe"]
                        try:
                            outputs = pipe(src_texts, src_lang=src_nllb, tgt_lang=tgt_nllb)
                        except TypeError:
                            try:
                                outputs = pipe(src_texts, source_lang=src_nllb, target_lang=tgt_nllb)
                            except Exception:
                                outputs = pipe(src_texts)
                        for j, out in enumerate(outputs):
                            trans_t = out.get("generated_text") if isinstance(out, dict) else str(out)
                            translated_by_index[idxs[j]] = trans_t

                    else:  # 'hf_model' direct generation
                        model, tokenizer = entry["pipe"]
                        # tokenize and move tensors to device
                        inputs = tokenizer(src_texts, return_tensors="pt", padding=True, truncation=True)
                        try:
                            import torch
                            if device == "cuda" and torch.cuda.is_available():
                                inputs = {k: v.to("cuda") for k, v in inputs.items()}
                        except Exception:
                            pass
                        # determine forced_bos_token_id for target NLLB tag
                        forced_bos = None
                        try:
                            if hasattr(tokenizer, "lang_code_to_id") and tgt_nllb in tokenizer.lang_code_to_id:
                                forced_bos = tokenizer.lang_code_to_id[tgt_nllb]
                        except Exception:
                            forced_bos = None
                        gen_kwargs = {"max_new_tokens": 256}
                        if forced_bos is not None:
                            gen_kwargs["forced_bos_token_id"] = forced_bos
                        out_ids = model.generate(**inputs, **gen_kwargs)
                        dec = tokenizer.batch_decode(out_ids, skip_special_tokens=True)
                        for j, text_out in enumerate(dec):
                            translated_by_index[idxs[j]] = text_out
                except Exception as e:
                    logger.warning(
                        "Translation failed for model '%s' %s->%s on a batch: %s",
                        model_id, src_iso, tgt_iso, e
                    )
                    for idx_j in idxs:
                        translated_by_index[idx_j] = None

            # assign back to segments for this target
            for i in indices:
                # default to None if translation missing
                seg_list[i][tgt_key] = translated_by_index.get(i)

    return {"translate_lang": targets, "data": seg_list}


if __name__ == "__main__":
    # sample segments (same structure as user provided)
    sample_segments = [
      {
        "start_time": 195.0,
        "end_time": 200.0,
        "lang": "hi",
        "text": " सिरी दीन कोर्या कोस"
      },
      {
        "start_time": 200.0,
        "end_time": 205.0,
        "lang": "hi",
        "text": " और जो आप इनके के नहीं से जो आप मत दिया करु दीन पुर्या कोर्स"
      },
      {
        "start_time": 205.0,
        "end_time": 210.0,
        "lang": "en",
        "text": " Sir, ask for the answer even here in Kerala state."
      },
      {
        "start_time": 210.0,
        "end_time": 210.005,
        "lang": "en",
        "text": ""
      }
    ]

    try:
        # Prefer relative import when run as a package; fall back to absolute/sibling imports
        try:
            from .whisper_util import analyze_file
        except Exception:
            try:
                from utils.whisper_util import analyze_file
            except Exception:
                from whisper_util import analyze_file
        # out_analyze = analyze_file(
        #     input_path="clips/lok30_00-08-00_00-11-30.mkv",   
        #     chunk_length_sec=10,          
        #     cleanup=True,
        # )
        #out = translate_segments("te", sample_segments)
        out = translate_segments(None, sample_segments)
        print(json.dumps(out, indent=2, ensure_ascii=False))
    except Exception as exc:
        logger.exception("Translation example failed: %s", exc)