import os
import math
import json
import pdb
import tempfile
import shutil
import time
import logging
from typing import List, Dict, Tuple, Iterable, Optional
from collections import Counter

from pydub import AudioSegment
import whisper

# configure simple logging
logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

# detect torch/cuda availability robustly
try:
    import torch
    _TORCH_AVAILABLE = True
    _CUDA_AVAILABLE = torch.cuda.is_available()
    logger.info(f"PyTorch available: {_TORCH_AVAILABLE}, CUDA available: {_CUDA_AVAILABLE}")
except Exception:
    _TORCH_AVAILABLE = False
    _CUDA_AVAILABLE = False
    logger.info("PyTorch not available; will use CPU for whisper if loaded.")


def _ensure_audio(input_path: str, out_path: str) -> None:
    """
    Convert input (audio/video) to wav mono 16k for consistent Whisper input.
    Requires ffmpeg (used by pydub).
    """
    t0 = time.perf_counter()
    logger.info("Converting input to WAV (mono, 16k)...")
    audio = AudioSegment.from_file(input_path)
    audio = audio.set_channels(1).set_frame_rate(16000)
    audio.export(out_path, format="wav")
    dt = time.perf_counter() - t0
    logger.info(f"Conversion done in {dt:.2f}s -> {out_path}")


def _prepare_working_wav(input_path: str) -> Tuple[str, str]:
    """
    Create temporary dir and converted working WAV path.
    Returns (tmpdir, working_wav_path).
    Caller should remove tmpdir when done.
    """
    tmpdir = tempfile.mkdtemp(prefix="whisper_work_")
    working_wav = os.path.join(tmpdir, "input_converted.wav")
    _ensure_audio(input_path, working_wav)
    return tmpdir, working_wav


def split_to_chunks(input_path: str, chunk_length_sec: int = 30) -> List[Tuple[float, float, str]]:
    """
    Split input audio/video into chunk files of chunk_length_sec seconds.
    Returns list of tuples: (start_sec, end_sec, chunk_filepath).
    """
    t0 = time.perf_counter()
    logger.info("Preparing temporary workspace and converting input...")
    tmpdir, working_wav = _prepare_working_wav(input_path)

    audio = AudioSegment.from_wav(working_wav)
    duration_ms = len(audio)
    chunk_ms = chunk_length_sec * 1000
    chunks: List[Tuple[float, float, str]] = []

    if duration_ms == 0:
        logger.warning("Input audio has zero length.")
        return chunks

    logger.info(f"Audio duration: {duration_ms/1000.0:.2f}s, chunk size: {chunk_length_sec}s")
    idx = 0
    for start_ms in range(0, duration_ms, chunk_ms):
        end_ms = min(start_ms + chunk_ms, duration_ms)
        chunk = audio[start_ms:end_ms]
        chunk_path = os.path.join(tmpdir, f"chunk_{idx}.wav")
        chunk.export(chunk_path, format="wav")
        chunks.append((start_ms / 1000.0, end_ms / 1000.0, chunk_path))
        idx += 1

    dt = time.perf_counter() - t0
    logger.info(f"Created {len(chunks)} chunks in {dt:.2f}s (tmpdir={tmpdir})")
    return chunks


def _load_whisper_model(model_name: str = "small", device: str = None):
    """
    Load a whisper model. Tries faster-whisper first (to avoid conflicts with other 'whisper' packages),
    then openai-whisper.

    Returns a dict: {"backend": "openai"|"faster_whisper", "model": model_obj}
    """
    if device is None:
        device = "cuda" if _CUDA_AVAILABLE else "cpu"
    else:
        if device == "cuda" and not _CUDA_AVAILABLE:
            logger.warning("CUDA requested but not available; falling back to CPU.")
            device = "cpu"

    logger.info(f"Loading Whisper model '{model_name}' on device '{device}'")
    t0 = time.perf_counter()

    # Prefer faster-whisper to avoid conflicts with other installed 'whisper' packages
    try:
        from faster_whisper import WhisperModel  # type: ignore
        compute_type = "float16" if device == "cuda" else "int8"
        model = WhisperModel(model_name, device=device, compute_type=compute_type)
        dt = time.perf_counter() - t0
        logger.info(f"faster-whisper model loaded in {dt:.2f}s")
        return {"backend": "faster_whisper", "model": model}
    except Exception as e:
        logger.debug(f"faster-whisper load failed: {e}")

    # Fallback to openai-whisper if available
    try:
        if hasattr(whisper, "load_model"):
            model = whisper.load_model(model_name, device=device)
            dt = time.perf_counter() - t0
            logger.info(f"openai/whisper model loaded in {dt:.2f}s")
            return {"backend": "openai", "model": model}
    except Exception as e:
        logger.debug(f"openai-whisper load failed: {e}")

    raise RuntimeError(
        "Could not load a Whisper model. Ensure you have installed either "
        "'openai-whisper' or 'faster-whisper' and there is no local file named "
        "'whisper.py' shadowing the package. Example install:\n"
        "  pip install -U openai-whisper faster-whisper\n"
    )


def _transcribe_path(model_info, path: str) -> Dict[str, Optional[str]]:
    """
    Transcribe a single audio file path using loaded model_info.
    Returns {"lang": <code or None>, "text": <str or None>}
    """
    backend = model_info["backend"]
    model = model_info["model"]
    try:
        if backend == "openai":
            out = model.transcribe(path, fp16=False)
            lang = out.get("language", None)
            text = out.get("text", None)
            return {"lang": lang, "text": text}
        else:
            segments, info = model.transcribe(path)
            segs = list(segments)
            text = "".join([getattr(s, "text", "") for s in segs])
            lang = getattr(info, "language", None)
            return {"lang": lang, "text": text}
    except Exception as e:
        logger.warning(f"Transcription failed for {path}: {e}")
        return {"lang": None, "text": None}


def detect_languages_for_chunks(model_info, chunks: List[Tuple[float, float, str]]) -> List[Dict]:
    """
    For every chunk path call whisper to detect language and return text.
    Returns list of dicts: [{"start_time": float, "end_time": float, "lang": str, "text": str}, ...]
    """
    backend = model_info["backend"]
    model = model_info["model"]

    results: List[Dict] = []
    total_chunks = len(chunks)
    if total_chunks == 0:
        return results

    logger.info(f"Detecting languages+text for {total_chunks} chunks using backend '{backend}'")
    overall_t0 = time.perf_counter()
    per_chunk_times = []

    for i, (start, end, path) in enumerate(chunks, start=1):
        t0 = time.perf_counter()
        logger.info(f"[{i}/{total_chunks}] Processing chunk {os.path.basename(path)} ({start:.2f}-{end:.2f}s)")
        info = _transcribe_path(model_info, path)
        dt = time.perf_counter() - t0
        per_chunk_times.append(dt)
        avg = sum(per_chunk_times) / len(per_chunk_times)
        remaining = total_chunks - i
        eta = remaining * avg
        logger.info(f"[{i}/{total_chunks}] done in {dt:.2f}s, avg {avg:.2f}s/ch, ETA {eta:.2f}s")
        results.append({"start_time": round(start, 3), "end_time": round(end, 3), "lang": info["lang"], "text": info["text"]})

    total_dt = time.perf_counter() - overall_t0
    logger.info(f"Language+text detection completed for {total_chunks} chunks in {total_dt:.2f}s")
    return results


def merge_consecutive_same_language(entries: List[Dict]) -> List[Dict]:
    """
    Merge adjacent entries if they have the same 'lang' value.
    Texts are concatenated for merged ranges.
    """
    if not entries:
        return []
    merged: List[Dict] = []
    cur = entries[0].copy()
    for e in entries[1:]:
        if cur["lang"] == e["lang"]:
            cur["end_time"] = e["end_time"]
            cur_text = cur.get("text") or ""
            e_text = e.get("text") or ""
            cur["text"] = (cur_text + " " + e_text).strip()
        else:
            merged.append(cur)
            cur = e.copy()
    merged.append(cur)
    logger.info(f"Merged into {len(merged)} segments from {len(entries)} chunks")
    return merged


def analyze_file(
    input_path: str,
    chunk_length_sec: int = 30,
    model_name: str = None,
    device: str = "cuda",
    cleanup: bool = True,
) -> List[Dict]:
    """
    High-level helper: split file, detect language+text per chunk and merge consecutive
    chunks with same language. Logs timing for each step and overall duration.
    """
    overall_t0 = time.perf_counter()
    logger.info(f"Starting analysis for '{input_path}' (chunk={chunk_length_sec}s, model={model_name or 'default'}, device={device})")

    model_name = model_name or "small"
    chunks = split_to_chunks(input_path, chunk_length_sec=chunk_length_sec)
    if not chunks:
        logger.warning("No chunks created; aborting.")
        return []

    tmpdir = os.path.dirname(chunks[0][2])

    # load model
    model_t0 = time.perf_counter()
    model_info = _load_whisper_model(model_name=model_name, device=device)
    model_dt = time.perf_counter() - model_t0
    logger.info(f"Model load time: {model_dt:.2f}s")

    # detect languages + text
    entries = detect_languages_for_chunks(model_info, chunks)

    # merge same-language adjacent segments
    merged = merge_consecutive_same_language(entries)

    # cleanup
    if cleanup:
        cleanup_t0 = time.perf_counter()
        try:
            shutil.rmtree(tmpdir)
            logger.info(f"Cleaned temporary dir {tmpdir}")
        except Exception as e:
            logger.warning(f"Failed to remove tmpdir {tmpdir}: {e}")
        cleanup_dt = time.perf_counter() - cleanup_t0
        logger.info(f"Cleanup time: {cleanup_dt:.2f}s")

    total_dt = time.perf_counter() - overall_t0
    logger.info(f"Overall analysis time: {total_dt:.2f}s")
    return merged


def analyze_file_windows(
    input_path: str,
    chunk_length_sec: int = 30,
    model_name: str = None,
    device: str = "cuda",
    cleanup: bool = True,
) -> List[Dict]:
    """
    Transcribe the whole file but return results grouped by time-windows of chunk_length_sec
    without creating a pre-split chunk list. Each window will contain keys:
      {"start_time": <sec>, "end_time": <sec>, "lang": <code>, "text": <transcribed text>}
    This function slices the converted working WAV in-memory and transcribes per-window.
    """
    overall_t0 = time.perf_counter()
    logger.info(f"Starting windowed analysis for '{input_path}' (window={chunk_length_sec}s, model={model_name or 'default'})")
    model_name = model_name or "small"
    model_info = _load_whisper_model(model_name=model_name, device=device)

    tmpdir, working_wav = _prepare_working_wav(input_path)
    try:
        audio = AudioSegment.from_wav(working_wav)
        duration_ms = len(audio)
        chunk_ms = chunk_length_sec * 1000
        windows: List[Dict] = []
        idx = 0
        while idx * chunk_ms < duration_ms:
            start_ms = idx * chunk_ms
            end_ms = min(start_ms + chunk_ms, duration_ms)
            seg = audio[start_ms:end_ms]
            seg_path = os.path.join(tmpdir, f"win_{idx}.wav")
            seg.export(seg_path, format="wav")
            info = _transcribe_path(model_info, seg_path)
            windows.append({"start_time": round(start_ms / 1000.0, 3), "end_time": round(end_ms / 1000.0, 3), "lang": info["lang"], "text": info["text"]})
            idx += 1
        total_dt = time.perf_counter() - overall_t0
        logger.info(f"Windowed analysis done in {total_dt:.2f}s, created {len(windows)} windows")
        return windows
    finally:
        if cleanup:
            try:
                shutil.rmtree(tmpdir)
                logger.info(f"Cleaned temporary dir {tmpdir}")
            except Exception:
                pass


def transcribe_given_ranges(
    input_path: str,
    ranges: Iterable[Dict],
    chunk_length_sec: int = 30,
    model_name: str = None,
    device: str = "cuda",
    cleanup: bool = True,
) -> List[Dict]:
    """
    Accepts an iterable of dicts that must contain 'start_time' and 'end_time' (seconds).
    Extra keys are ignored. For each range, the function will internally chunk the range
    into chunk_length_sec pieces, transcribe each piece, then combine texts and pick the
    most common detected language (fallback to first non-None).
    Returns list of dicts: {"start_time":..., "end_time":..., "lang":..., "text":...}
    """
    overall_t0 = time.perf_counter()
    logger.info(f"Transcribing provided ranges (chunk={chunk_length_sec}s) for '{input_path}'")
    model_name = model_name or "small"
    model_info = _load_whisper_model(model_name=model_name, device=device)

    tmpdir, working_wav = _prepare_working_wav(input_path)
    try:
        audio = AudioSegment.from_wav(working_wav)
        duration_ms = len(audio)
        results: List[Dict] = []
        for idx, r in enumerate(ranges):
            s = float(r.get("start_time", 0.0))
            e = float(r.get("end_time", min(duration_ms / 1000.0, float(r.get("end_time", duration_ms / 1000.0)))))
            if e <= s:
                logger.warning(f"Range #{idx} invalid (end <= start): start={s}, end={e}; skipping")
                continue
            logger.info(f"[range {idx}] Processing requested range {s:.2f}-{e:.2f}s")
            start_ms = int(s * 1000)
            end_ms = int(e * 1000)
            chunk_ms = chunk_length_sec * 1000
            collected_texts: List[str] = []
            langs: List[Optional[str]] = []
            sub_idx = 0
            for sub_start in range(start_ms, end_ms, chunk_ms):
                sub_end = min(sub_start + chunk_ms, end_ms)
                seg = audio[sub_start:sub_end]
                seg_path = os.path.join(tmpdir, f"range{idx}_part{sub_idx}.wav")
                seg.export(seg_path, format="wav")
                info = _transcribe_path(model_info, seg_path)
                if info.get("text"):
                    collected_texts.append(info["text"].strip())
                langs.append(info.get("lang"))
                sub_idx += 1
            combined_text = " ".join(t for t in collected_texts if t)
            # pick most common non-None lang, else first non-None, else None
            lang_counts = Counter([l for l in langs if l])
            lang = None
            if lang_counts:
                lang = lang_counts.most_common(1)[0][0]
            else:
                lang = next((l for l in langs if l), None)
            results.append({"start_time": round(s, 3), "end_time": round(e, 3), "lang": lang, "text": combined_text})
        total_dt = time.perf_counter() - overall_t0
        logger.info(f"Ranges transcription completed in {total_dt:.2f}s for {len(results)} ranges")
        return results
    finally:
        if cleanup:
            try:
                shutil.rmtree(tmpdir)
                logger.info(f"Cleaned temporary dir {tmpdir}")
            except Exception:
                pass


if __name__ == "__main__":
    # import argparse

    # parser = argparse.ArgumentParser(description="Run examples for whisper_util functions")
    # parser.add_argument("input", nargs="?", default="clips/lok30_00-08-00_00-11-30.mkv", help="Path to audio/video file")
    # parser.add_argument("--chunk", type=int, default=30, help="Chunk/window length in seconds (default 30)")
    # parser.add_argument("--model", default=None, help="Model name (default 'small')")
    # parser.add_argument("--device", default="cuda", help="Device to run model on (default 'cuda')")
    # parser.add_argument("--no-cleanup", action="store_true", help="Do not remove temporary files after run")
    # args = parser.parse_args()

    # input_path = args.input
    # cleanup = not args.no_cleanup

    # 1) Example run for analyze_file (split -> per-chunk lang detection -> merge)
    try:
    #     logger.info("Example: running analyze_file()")
    #     # out_analyze = analyze_file(
    #     #     input_path,
    #     #     chunk_length_sec=args.chunk,
    #     #     model_name=args.model,
    #     #     device=args.device,
    #     #     cleanup=cleanup,
    #     # )
        out_analyze = analyze_file(
            input_path="clips/lok30_00-08-00_00-11-30.mkv",   
            chunk_length_sec=15,          
            cleanup=True,
        )
        print("\n=== analyze_file output ===")
        print(json.dumps(out_analyze, indent=2, ensure_ascii=False))
    #     pdb.set_trace()
    except Exception as e:
        logger.exception(f"analyze_file failed: {e}")

    # 2) Example run for analyze_file_windows (windowed transcription without pre-splitting)
    # if "analyze_file_windows" in globals():
    #     try:
    #         logger.info("Example: running analyze_file_windows()")
    #         # out_windows = analyze_file_windows(
    #         #     input_path,
    #         #     chunk_length_sec=args.chunk,
    #         #     model_name=args.model,
    #         #     device=args.device,
    #         #     cleanup=cleanup,
    #         # )
    #         out_windows = analyze_file_windows(
    #         input_path="clips/lok30_00-08-00_00-11-30.mkv",    
    #         chunk_length_sec=10,  ### 10 founds good ; 5 missing context and giving false.        
    #         cleanup=True,
    #         )
    #         print("\n=== analyze_file_windows output ===")
    #         print(json.dumps(out_windows, indent=2, ensure_ascii=False))
    #         pdb.set_trace()
    #     except Exception as e:
    #         logger.exception(f"analyze_file_windows failed: {e}")
    # else:
    #     logger.info("analyze_file_windows not defined in this module; skipping example")

    # # 3) Example run for transcribe_given_ranges (user-provided time ranges)
    # sample_ranges = [
    #     {"start_time": 0.0, "end_time": min(30.0, 999999.0)},
    #     {"start_time": 30.0, "end_time": 60.0},
    # ]
    # if "transcribe_given_ranges" in globals():
    #     try:
    #         logger.info("Example: running transcribe_given_ranges() for sample ranges")
    #         # out_ranges = transcribe_given_ranges(
    #         #     input_path,
    #         #     sample_ranges,
    #         #     chunk_length_sec=args.chunk,
    #         #     model_name=args.model,
    #         #     device=args.device,
    #         #     cleanup=cleanup,
    #         # )
    #         out_ranges = transcribe_given_ranges(
    #         input_path="clips/lok30_00-08-00_00-11-30.mkv",   
    #         sample_ranges = sample_ranges,
    #         cleanup=True
    #         )
    #         print("\n=== transcribe_given_ranges output ===")
    #         print(json.dumps(out_ranges, indent=2, ensure_ascii=False))
    #         pdb.set_trace()
    #     except Exception as e:
    #         logger.exception(f"transcribe_given_ranges failed: {e}")
    # else:
    #     logger.info("transcribe_given_ranges not defined in this module; skipping example")
