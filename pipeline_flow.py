#!/usr/bin/env python3
"""
pipeline_flow.py
================
Orchestrated pipeline for recorded video processing using Prefect,
MinIO, Langfuse, and Valkey/Postgres integration.

Pipeline Stages:
1. Stage 1: Ad & Buffer Cleaner (1-sec sampling, Hough/OCR, lossless FFmpeg merge).
2. Stage 2: Speaker OCR & YouTube Chapter Generator:
   - Interval-based frame sampling (default: every 2.0s) for efficient processing.
   - Lower-third ROI extraction (x: 7, y: 526, w: 819, h: 819) targeting speaker/MP title cards.
   - Optical character recognition via RapidOCR (ONNX Runtime, with PaddleOCR/EasyOCR fallbacks).
   - Speaker transition tracking, name extraction, and deduplication of consecutive frames.
   - YouTube chapter compliance enforcement:
     * First chapter guaranteed at 00:00 (e.g., 'Proceedings Begin').
     * Minimum chapter spacing (>= 15s between chapter markers).
     * Minimum 3 chapters guaranteed (synthesizes structured intervals if fewer speakers detected).
   - Exports YouTube description format (chapters.txt) and structured JSON (chapters.json).
   - Uploads artifacts to MinIO bucket and logs execution traces to Langfuse.
3. Stage 3: Multi-Language Translation & Voice Dubbing (NLLB + Edge-TTS/XTTS + SRTs).
4. Stage 4: YouTube Publisher (Resumable upload, chapters, multilingual captions).
   NOTE: By default, YouTube upload is SKIPPED. Use --upload-youtube to enable.

Execution Examples:
    # Run full pipeline except YouTube (default)
    python pipeline_flow.py --input video.mp4 --langs hi te

    # Run only Stage 1 (clean video)
    python pipeline_flow.py --input video.mp4 --steps clean

    # Run only Stage 2 (Speaker OCR & YouTube chapters)
    python pipeline_flow.py --input video.mp4 --steps chapters

    # Run specific multiple steps (e.g. chapters and dubbing only)
    python pipeline_flow.py --input video.mp4 --steps chapters dubbing

    # Run starting from a specific step onwards
    python pipeline_flow.py --input video.mp4 --from-step dubbing

    # Process only a specific time range (seconds or HH:MM:SS / MM:SS)
    python pipeline_flow.py --input video.mp4 --start-time 00:01:00 --end-time 00:05:00

    # Run only YouTube upload (using previously saved state/artifacts)
    python pipeline_flow.py --input video.mp4 --steps youtube --upload-youtube
"""

import os
import sys
import json
import logging
import argparse
from pathlib import Path
from datetime import datetime
from typing import List, Dict, Any, Optional, Union

# Workspace path setup
PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from utils.ffmpeg_util import FFmpegUtil, run_async

# Optional Prefect integration with graceful fallback
try:
    from prefect import flow, task
    PREFECT_AVAILABLE = True
except ImportError:
    PREFECT_AVAILABLE = False

    def task(*args, **kwargs):
        def decorator(fn):
            return fn
        return decorator

    def flow(*args, **kwargs):
        def decorator(fn):
            return fn
        return decorator

# Lazy-loaded utility classes
VideoCleaner = None
ChapterGenerator = None
AudioTranslation = None
YouTubePublisher = None

def _get_video_cleaner():
    global VideoCleaner
    if VideoCleaner is None:
        from utils.video_cleaner import VideoCleaner as VC
        VideoCleaner = VC
    return VideoCleaner

def _get_chapter_generator():
    global ChapterGenerator
    if ChapterGenerator is None:
        from utils.chapter_generator import ChapterGenerator as CG
        ChapterGenerator = CG
    return ChapterGenerator

def _get_audio_translation():
    global AudioTranslation
    if AudioTranslation is None:
        from utils.audio_translation import AudioTranslation as AT
        AudioTranslation = AT
    return AudioTranslation

def _get_youtube_publisher():
    global YouTubePublisher
    if YouTubePublisher is None:
        from utils.youtube_publisher import YouTubePublisher as YP
        YouTubePublisher = YP
    return YouTubePublisher

def _publish_prefect_artifact(key: str, markdown: str, description: str = ""):
    """Publishes a formatted Markdown card directly into the Prefect Web UI."""
    if PREFECT_AVAILABLE:
        try:
            from prefect.artifacts import create_markdown_artifact
            create_markdown_artifact(key=key, markdown=markdown, description=description)
        except Exception as exc:
            logger.debug(f"Prefect artifact creation skipped: {exc}")

from utils.integrations import (
    observe,
    set_span_output,
    flush_telemetry,
    publish_directory,
    upload_file_to_minio,
)

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("RecordedVideoPipeline")

ALL_STEPS = ["clean", "chapters", "dubbing", "youtube"]
STEP_ALIASES = {
    "1": "clean", "clean": "clean", "cleaner": "clean", "video_clean": "clean",
    "2": "chapters", "chapters": "chapters", "chapter": "chapters", "ocr": "chapters", "metadata": "chapters",
    "3": "dubbing", "dubbing": "dubbing", "dub": "dubbing", "audio": "dubbing", "translate": "dubbing", "translation": "dubbing",
    "4": "youtube", "youtube": "youtube", "yt": "youtube", "publish": "youtube", "upload": "youtube"
}


class StateManager:
    """Manages stage state checkpoints in JSON to allow resuming on failure."""
    def __init__(self, state_file: str):
        self.state_file = state_file
        self.state: Dict[str, Any] = {}
        self.load()

    def load(self):
        if os.path.exists(self.state_file):
            try:
                with open(self.state_file, "r", encoding="utf-8") as f:
                    self.state = json.load(f)
            except Exception:
                self.state = {}

    def save(self):
        os.makedirs(os.path.dirname(os.path.abspath(self.state_file)), exist_ok=True)
        with open(self.state_file, "w", encoding="utf-8") as f:
            json.dump(self.state, f, indent=2, ensure_ascii=False)

    def get_stage(self, stage_name: str) -> Optional[Dict[str, Any]]:
        return self.state.get(stage_name)

    def set_stage(self, stage_name: str, data: Dict[str, Any]):
        self.state[stage_name] = data
        self.save()


parse_time_to_seconds = FFmpegUtil.parse_time_to_seconds


@task(name="Stage 0: Trim Time Range", retries=1, retry_delay_seconds=2)
def trim_video_task(
    source_video: str,
    output_path: str,
    start_sec: Optional[float] = None,
    end_sec: Optional[float] = None,
    state_mgr: Optional[StateManager] = None,
    ffmpeg_util: Optional[FFmpegUtil] = None,
) -> Dict[str, Any]:
    """Losslessly slices source_video to [start_sec, end_sec] using FFmpegUtil."""
    stage_key = "stage_0_trim"
    if state_mgr:
        cached = state_mgr.get_stage(stage_key)
        if (
            cached
            and cached.get("status") == "COMPLETED"
            and cached.get("source_video") == source_video
            and cached.get("start_time_sec") == start_sec
            and cached.get("end_time_sec") == end_sec
        ):
            cached_path = cached.get("clipped_video_path")
            if cached_path and os.path.exists(cached_path) and os.path.getsize(cached_path) > 0:
                logger.info(f"⚡ [Stage 0] Reusing cached trimmed clip: {cached_path}")
                return cached

    ffmpeg = ffmpeg_util or FFmpegUtil()
    logger.info(
        f"✂️ [Stage 0] Trimming input ({start_sec or 0.0:.2f}s -> "
        f"{f'{end_sec:.2f}s' if end_sec is not None else 'EOF'}) -> {output_path}"
    )
    clipped_path = run_async(
        ffmpeg.trim_media(
            input_file=source_video,
            output_path=output_path,
            start_time=start_sec,
            end_time=end_sec,
            copy=True,
        )
    )

    result = {
        "status": "COMPLETED",
        "source_video": source_video,
        "start_time_sec": start_sec,
        "end_time_sec": end_sec,
        "clipped_video_path": clipped_path,
    }
    if state_mgr:
        state_mgr.set_stage(stage_key, result)
    return result


# ---------------------------------------------------------------------------
# PREFECT TASKS
# ---------------------------------------------------------------------------
@task(name="Stage 1: Clean Video", retries=2, retry_delay_seconds=5)
def clean_video_task(
    input_video: str,
    output_dir: str,
    state_mgr: Optional[StateManager] = None,
) -> Dict[str, Any]:
    """Runs Ad & Buffer Cleaner or retrieves from checkpoint."""
    stage_key = "stage_1_clean"
    if state_mgr:
        cached = state_mgr.get_stage(stage_key)
        if cached and cached.get("status") == "COMPLETED":
            clean_path = cached.get("clean_video_path")
            if clean_path and os.path.exists(clean_path):
                logger.info(f"⚡ [Stage 1] Reusing cached clean video: {clean_path}")
                return cached

    logger.info("🎬 [Stage 1] Starting Ad & Buffer Removal...")
    cleaner = _get_video_cleaner()(sample_interval=1.0)
    result = cleaner.process(video_path=input_video, output_dir=output_dir)

    if state_mgr:
        state_mgr.set_stage(stage_key, result)

    _publish_prefect_artifact(
        key="stage-1-clean-video",
        markdown=f"""## Stage 1: Video Cleaner Report
- **Original Duration:** {result.get('original_duration_sec', 0):.1f}s
- **Clean Duration:** {result.get('clean_duration_sec', 0):.1f}s
- **Ad/Buffer Removed:** {result.get('removed_duration_sec', 0):.1f}s
- **Clean Video:** `{result.get('clean_video_path')}`
""",
        description="Stage 1 Video Cleaning Stats",
    )
    return result


@task(name="Stage 2: Generate Chapters", retries=2, retry_delay_seconds=5)
def generate_chapters_task(
    clean_video: str,
    output_dir: str,
    state_mgr: Optional[StateManager] = None,
) -> Dict[str, Any]:
    """
    Stage 2: Speaker OCR & YouTube Chapter Generator.

    Workflow:
    - Checks StateManager (pipeline_state.json) for existing Stage 2 results to avoid redundant work.
    - Samples clean video frames at 2.0-second intervals to detect lower-third speaker title cards.
    - Crops the lower-third region of interest (ROI) and runs RapidOCR (with ONNX Runtime / fallbacks).
    - Identifies speaker name cards, tracks transitions, and removes consecutive duplicates.
    - Validates YouTube chapter constraints:
        * Mandatory first chapter at 00:00 (e.g., 'Proceedings Begin').
        * Minimum chapter duration (>= 15s between chapter markers).
        * Minimum of 3 chapters (synthesizes structured divisions if fewer speakers detected).
    - Writes YouTube-compatible chapters.txt (ready for description) and structured chapters.json.
    - Uploads chapter files to MinIO storage and records execution trace spans in Langfuse.
    - Publishes a formatted Markdown card in the Prefect Web UI.

    Args:
        clean_video: Absolute or relative path to the cleaned video file.
        output_dir: Base directory where output/<video_stem>/ is stored.
        state_mgr: Optional StateManager for checkpointing and resuming stages.

    Returns:
        Dict[str, Any]: Dictionary containing status, chapter_count, formatted_chapters,
                        chapters_txt_path, chapters_json_path, and MinIO keys.
    """
    stage_key = "stage_2_chapters"
    if state_mgr:
        cached = state_mgr.get_stage(stage_key)
        if cached and cached.get("status") == "COMPLETED":
            txt_path = cached.get("chapters_txt_path")
            if txt_path and os.path.exists(txt_path):
                logger.info("⚡ [Stage 2] Reusing cached chapters.")
                return cached

    logger.info("📜 [Stage 2] Generating YouTube Chapters from Title Cards...")
    generator = _get_chapter_generator()(sample_interval=2.0)
    result = generator.generate(video_path=clean_video, output_dir=output_dir)

    if state_mgr:
        state_mgr.set_stage(stage_key, result)

    _publish_prefect_artifact(
        key="stage-2-chapters",
        markdown=f"""## Stage 2: YouTube Chapters Report
- **Total Chapters:** {result.get('chapter_count', 0)}

```text
{result.get('formatted_chapters', '')}
```
""",
        description="Stage 2 Chapters",
    )
    return result


@task(name="Stage 3: Multi-Language Dubbing", retries=2, retry_delay_seconds=10)
def translate_and_dub_task(
    clean_video: str,
    target_langs: List[str],
    output_dir: str,
    state_mgr: Optional[StateManager] = None,
) -> Dict[str, Any]:
    """
    Stage 3: Multi-Language Translation & Voice Dubbing.

    Workflow:
    - Checks StateManager (pipeline_state.json) to reuse cached multilingual dubbing package.
    - Extracts 16kHz mono audio (original_audio.wav) and voice sample (speaker_reference_sample.wav).
    - Runs Whisper ASR to transcribe speech into timestamped segments and detect source language.
    - Saves raw source transcript:
        * transcript_original.json (timestamped segments & full text)
        * transcript_original.txt (clean text)
        * subtitles_<source_lang>.srt (original language subtitles)
    - Translates segments into target languages using NLLB-200 / deep-translator.
    - Saves side-by-side pairs (start, end, source_text, translated_text) to translations.json.
    - Synthesizes neural audio (Edge-TTS / XTTS-v2 voice cloning) and creates subtitles (<lang>.srt).
    - Synchronizes audio duration to video length via FFmpeg atempo/apad (.m4a AAC @ 192k).
    - Packages manifest.json and upload instructions, uploading everything to MinIO.
    """
    stage_key = "stage_3_dubbing"
    if state_mgr:
        cached = state_mgr.get_stage(stage_key)
        if cached and cached.get("status") == "COMPLETED":
            logger.info("⚡ [Stage 3] Reusing cached multilingual dubbing package.")
            return cached

    if not target_langs:
        logger.info("⏩ [Stage 3] No target languages provided; skipping dubbing.")
        result = {"status": "SKIPPED", "audio_files": {}, "srt_files": {}}
    else:
        logger.info(f"🎙️ [Stage 3] Dubbing into languages: {target_langs}...")
        translator = _get_audio_translation()(output_base_dir=output_dir)
        clean_stem = Path(clean_video).stem.replace("_clean", "")
        dub_result = translator.process(
            input_path=clean_video,
            lang_list=target_langs,
            use_cloning=False,  # Neural fallback default
            output_folder_name=clean_stem,
        )
        audio_files = dub_result.get("audio_tracks") or {
            lang: info.get("audio_path", "") for lang, info in dub_result.get("translations", {}).items()
        }
        srt_files = dub_result.get("subtitles") or {
            lang: info.get("subtitle_path", "") for lang, info in dub_result.get("translations", {}).items()
        }
        manifest_path = dub_result.get("manifest_path") or os.path.join(
            dub_result.get("output_directory", ""), "manifest.json"
        )
        result = {
            "status": "COMPLETED",
            "audio_files": audio_files,
            "srt_files": srt_files,
            "manifest_path": manifest_path,
            "transcript_original": dub_result.get("transcript_original", {}),
            "translations_json_path": dub_result.get("translations_json_path"),
        }

    if state_mgr:
        state_mgr.set_stage(stage_key, result)

    _publish_prefect_artifact(
        key="stage-3-dubbing",
        markdown=f"""## Stage 3: Multilingual Dubbing Report
- **Source Language:** {result.get('transcript_original', {}).get('source_language_name', 'Auto-detected')}
- **Languages Dubbed:** {', '.join(result.get('audio_files', {}).keys())}
- **Audio Tracks (.m4a):** {len(result.get('audio_files', {}))}
- **Subtitles (.srt):** {len(result.get('srt_files', {}))}
- **Original Transcript:** `{result.get('transcript_original', {}).get('json_file', 'transcript_original.json')}`
- **Side-by-Side Translations:** `translations.json`
""",
        description="Stage 3 Dubbing Summary",
    )
    return result


@task(name="Stage 4: Publish to YouTube", retries=2, retry_delay_seconds=5)
def publish_to_youtube_task(
    clean_video: str,
    chapters_text: str,
    srt_files: Dict[str, str],
    title: str,
    description: str,
    privacy_status: str,
    output_dir: str,
    state_mgr: Optional[StateManager] = None,
) -> Dict[str, Any]:
    """Publishes video, chapters, and captions to YouTube (or packages manifest)."""
    stage_key = "stage_4_publish"
    if state_mgr:
        cached = state_mgr.get_stage(stage_key)
        if cached and cached.get("status") in ("PUBLISHED", "PACKAGED"):
            logger.info("⚡ [Stage 4] Reusing cached publication record.")
            return cached

    logger.info("🚀 [Stage 4] Publishing to YouTube / Packaging manifest...")
    publisher = _get_youtube_publisher()()
    result = publisher.publish(
        video_path=clean_video,
        title=title,
        description=description,
        chapters_text=chapters_text,
        srt_files=srt_files,
        privacy_status=privacy_status,
        output_dir=output_dir,
    )

    if state_mgr:
        state_mgr.set_stage(stage_key, result)

    _publish_prefect_artifact(
        key="stage-4-youtube",
        markdown=f"""## Stage 4: YouTube Publishing Report
- **Status:** `{result.get('status')}`
- **Destination:** {result.get('youtube_url', result.get('manifest_path', 'N/A'))}
""",
        description="Stage 4 YouTube Report",
    )
    return result


# ---------------------------------------------------------------------------
# PREFECT FLOW
# ---------------------------------------------------------------------------
@flow(name="recorded-video-pipeline", log_prints=True)
def recorded_video_pipeline(
    input_video: str,
    target_langs: Optional[List[str]] = None,
    output_dir: str = "output",
    steps: Optional[List[str]] = None,
    from_step: Optional[str] = None,
    clean_video_override: Optional[str] = None,
    skip_clean: bool = False,
    skip_chapters: bool = False,
    skip_dub: bool = False,
    upload_youtube: bool = False,
    privacy_status: str = "unlisted",
    video_title: Optional[str] = None,
    start_time: Optional[Union[str, float, int]] = None,
    end_time: Optional[Union[str, float, int]] = None,
) -> Dict[str, Any]:
    """
    Main orchestrated workflow for recorded videos.
    Supports running specific steps, starting from a given step, time slicing, and granular skipping.
    """
    input_path = os.path.abspath(input_video)
    if not os.path.exists(input_path):
        raise FileNotFoundError(f"Input video not found: {input_path}")

    start_sec = FFmpegUtil.parse_time_to_seconds(start_time)
    end_sec = FFmpegUtil.parse_time_to_seconds(end_time)
    if start_sec is not None and end_sec is not None and end_sec <= start_sec:
        raise ValueError(f"end_time ({end_time}) must be greater than start_time ({start_time}).")

    has_slice = (start_sec is not None and start_sec > 0) or (end_sec is not None)

    orig_stem = Path(input_path).stem
    base_name = f"{orig_stem}_{FFmpegUtil.build_slice_tag(start_sec, end_sec)}" if has_slice else orig_stem
    run_dir = os.path.join(output_dir, base_name)
    os.makedirs(run_dir, exist_ok=True)

    state_mgr = StateManager(os.path.join(run_dir, "pipeline_state.json"))
    target_langs = target_langs or ["hi", "te", "en"]
    title = video_title or f"Parliament Proceedings - {base_name}"
    description = f"Recorded parliamentary session debate.\nProcessed with automatic ad removal, OCR, and AI translation."

    # -----------------------------------------------------------------------
    # Step Resolution Logic
    # -----------------------------------------------------------------------
    if steps:
        active_steps = []
        for s in steps:
            norm = STEP_ALIASES.get(str(s).lower().strip())
            if norm and norm not in active_steps:
                active_steps.append(norm)
    elif from_step:
        norm_from = STEP_ALIASES.get(str(from_step).lower().strip())
        if norm_from and norm_from in ALL_STEPS:
            start_idx = ALL_STEPS.index(norm_from)
            active_steps = list(ALL_STEPS[start_idx:])
            # If upload_youtube is not enabled, do not include youtube unless started directly from it
            if not upload_youtube and "youtube" in active_steps and norm_from != "youtube":
                active_steps.remove("youtube")
        else:
            raise ValueError(f"Unknown from_step: '{from_step}'. Valid steps are: {ALL_STEPS}")
    else:
        # Default: clean, chapters, dubbing. YouTube is SKIPPED by default!
        active_steps = ["clean", "chapters", "dubbing"]
        if upload_youtube:
            active_steps.append("youtube")

    # Apply individual skip flags
    if skip_clean and "clean" in active_steps:
        active_steps.remove("clean")
    if skip_chapters and "chapters" in active_steps:
        active_steps.remove("chapters")
    if skip_dub and "dubbing" in active_steps:
        active_steps.remove("dubbing")
    if not upload_youtube and "youtube" in active_steps and (not steps or "youtube" not in [STEP_ALIASES.get(s.lower()) for s in (steps or [])]):
        active_steps.remove("youtube")

    logger.info("=" * 65)
    logger.info("🚀 STARTING RECORDED VIDEO PROCESSING WORKFLOW")
    logger.info(f"   Input Video    : {input_path}")
    if has_slice:
        logger.info(
            f"   Time Range     : {start_sec or 0.0:.2f}s -> "
            f"{f'{end_sec:.2f}s' if end_sec is not None else 'EOF'}"
        )
    logger.info(f"   Active Steps   : {active_steps}")
    logger.info(f"   Target Langs   : {target_langs}")
    logger.info(f"   YouTube Upload : {'ENABLED' if 'youtube' in active_steps else 'SKIPPED (default)'}")
    logger.info(f"   Run Directory  : {run_dir}")
    logger.info(f"   Prefect Mode   : {'Native Prefect Engine' if PREFECT_AVAILABLE else 'Standalone State Runner'}")
    logger.info("=" * 65)

    with observe(
        "pipeline.recorded_video",
        input={
            "video": input_path,
            "active_steps": active_steps,
            "start_time_sec": start_sec,
            "end_time_sec": end_sec,
        },
        metadata={
            "video_name": base_name,
            "target_langs": target_langs,
            "active_steps": active_steps,
            "start_time_sec": start_sec,
            "end_time_sec": end_sec,
            "youtube_upload_requested": upload_youtube,
            "prefect_mode": "Native Prefect Engine" if PREFECT_AVAILABLE else "Standalone State Runner",
        },
        tags=["recorded-video", "pipeline", base_name],
        session_id=base_name,
        span_kind="CHAIN",
    ) as main_span:
        # -------------------------------------------------------------------
        # Stage 0: Optional Time-Range Slice
        # -------------------------------------------------------------------
        working_input = input_path
        trim_source = input_path
        if "clean" not in active_steps and clean_video_override and os.path.exists(clean_video_override):
            trim_source = os.path.abspath(clean_video_override)

        if has_slice:
            ffmpeg_util = FFmpegUtil()
            source_duration = run_async(ffmpeg_util.probe_duration(trim_source))
            if source_duration is not None:
                if start_sec is not None and start_sec >= source_duration:
                    raise ValueError(
                        f"start_time ({start_sec:.2f}s) is >= media duration ({source_duration:.2f}s)."
                    )
                if end_sec is not None and end_sec > source_duration:
                    logger.warning(
                        f"Clamping end_time ({end_sec:.2f}s) to media duration ({source_duration:.2f}s)."
                    )
                    end_sec = source_duration

            ext = Path(trim_source).suffix or ".mp4"
            clipped_filename = (
                f"{base_name}_clean{ext}" if trim_source != input_path else f"{base_name}{ext}"
            )
            clipped_path = os.path.join(run_dir, clipped_filename)
            trim_res = trim_video_task(
                source_video=trim_source,
                output_path=clipped_path,
                start_sec=start_sec,
                end_sec=end_sec,
                state_mgr=state_mgr,
                ffmpeg_util=ffmpeg_util,
            )
            working_input = trim_res["clipped_video_path"]

        # -------------------------------------------------------------------
        # Stage 1: Clean Video
        # -------------------------------------------------------------------
        if "clean" in active_steps:
            clean_res = clean_video_task(
                input_video=working_input,
                output_dir=output_dir,
                state_mgr=state_mgr,
            )
            clean_video_path = clean_res.get("clean_video_path", working_input)
        else:
            # Re-use cached clean video from state or override, else fallback to working_input
            cached_s1 = state_mgr.get_stage("stage_1_clean")
            if has_slice and trim_source != input_path:
                clean_video_path = working_input
                logger.info(f"⏩ [Stage 1 Skipped] Using sliced clean video override: {clean_video_path}")
            elif clean_video_override and os.path.exists(clean_video_override) and not has_slice:
                clean_video_path = os.path.abspath(clean_video_override)
                logger.info(f"⏩ [Stage 1 Skipped] Using provided clean video override: {clean_video_path}")
            elif cached_s1 and cached_s1.get("clean_video_path") and os.path.exists(cached_s1["clean_video_path"]):
                clean_video_path = cached_s1["clean_video_path"]
                logger.info(f"⏩ [Stage 1 Skipped] Using previously cleaned video: {clean_video_path}")
            else:
                clean_video_path = working_input
                logger.info(f"⏩ [Stage 1 Skipped] Using input video: {clean_video_path}")
            clean_res = {"status": "SKIPPED", "clean_video_path": clean_video_path}

        # -------------------------------------------------------------------
        # Stage 2: Generate Chapters
        # -------------------------------------------------------------------
        if "chapters" in active_steps:
            chapter_res = generate_chapters_task(
                clean_video=clean_video_path,
                output_dir=output_dir,
                state_mgr=state_mgr,
            )
            chapters_text = chapter_res.get("formatted_chapters", "")
        else:
            cached_s2 = state_mgr.get_stage("stage_2_chapters") or {}
            chapters_text = cached_s2.get("formatted_chapters", "")
            chapter_res = {"status": "SKIPPED", "chapter_count": cached_s2.get("chapter_count", 0)}
            logger.info("⏩ [Stage 2 Skipped] Chapters generation skipped.")

        # -------------------------------------------------------------------
        # Stage 3: Translate and Dub
        # -------------------------------------------------------------------
        if "dubbing" in active_steps:
            dub_res = translate_and_dub_task(
                clean_video=clean_video_path,
                target_langs=target_langs,
                output_dir=output_dir,
                state_mgr=state_mgr,
            )
            srt_files = dub_res.get("srt_files", {})
        else:
            cached_s3 = state_mgr.get_stage("stage_3_dubbing") or {}
            srt_files = cached_s3.get("srt_files", {})
            dub_res = {"status": "SKIPPED", "audio_files": cached_s3.get("audio_files", {})}
            logger.info("⏩ [Stage 3 Skipped] Multilingual dubbing skipped.")

        # -------------------------------------------------------------------
        # Stage 4: YouTube Publish
        # -------------------------------------------------------------------
        if "youtube" in active_steps:
            pub_res = publish_to_youtube_task(
                clean_video=clean_video_path,
                chapters_text=chapters_text,
                srt_files=srt_files,
                title=title,
                description=description,
                privacy_status=privacy_status,
                output_dir=output_dir,
                state_mgr=state_mgr,
            )
        else:
            pub_res = {"status": "SKIPPED_BY_DEFAULT", "message": "Use --upload-youtube to enable YouTube publishing."}
            logger.info("⏩ [Stage 4 Skipped] YouTube upload skipped by default. (Pass --upload-youtube to run).")

        # Publish final bundle to MinIO
        minio_bundle_uri = publish_directory(run_dir, prefix=base_name)

        final_summary = {
            "status": "SUCCESS",
            "active_steps": active_steps,
            "start_time_sec": start_sec,
            "end_time_sec": end_sec,
            "clean_video": clean_video_path,
            "chapter_count": chapter_res.get("chapter_count", 0),
            "languages_dubbed": list(dub_res.get("audio_files", {}).keys()),
            "youtube": pub_res,
            "minio_bundle_uri": minio_bundle_uri,
        }

        set_span_output(main_span, final_summary)
        flush_telemetry()

        logger.info("=" * 65)
        logger.info("🎉 WORKFLOW RUN COMPLETE")
        logger.info(f"   Steps Executed : {active_steps}")
        logger.info(f"   Clean Video    : {clean_video_path}")
        logger.info(f"   Chapters       : {chapter_res.get('chapter_count', 0)} generated")
        logger.info(f"   YouTube Status : {pub_res.get('status')}")
        if minio_bundle_uri:
            logger.info(f"   MinIO URI      : {minio_bundle_uri}")
        logger.info("=" * 65)

        return final_summary


def main():
    parser = argparse.ArgumentParser(
        description="""
Orchestrated Recorded Video Pipeline
=====================================
Stages:
  1. clean    : Ad & buffer removal (EDL + lossless FFmpeg merge)
  2. chapters : Speaker OCR title cards & YouTube chapters
  3. dubbing  : Multi-language ASR, NLLB translation, TTS dubbing & SRTs
  4. youtube  : YouTube Data API upload (SKIPPED by default)
""",
        formatter_class=argparse.RawTextHelpFormatter,
    )
    parser.add_argument("--input", "-i", default=None, help="Path to input video file (.mp4, .mkv, etc.)")
    parser.add_argument(
        "--serve",
        action="store_true",
        help="Register and serve flow in Prefect Web UI (http://localhost:4200) to trigger runs from the browser.",
    )
    parser.add_argument("--langs", "-l", nargs="+", default=["hi", "te", "en"], help="Target languages for dubbing (default: hi te en)")
    parser.add_argument("--output-dir", "-o", default="output", help="Output directory (default: 'output')")
    parser.add_argument(
        "--start-time", "--start_time",
        dest="start_time",
        default=None,
        help="Optional start time to slice input (seconds, MM:SS, or HH:MM:SS). Example: --start-time 00:01:30",
    )
    parser.add_argument(
        "--end-time", "--end_time",
        dest="end_time",
        default=None,
        help="Optional end time to slice input (seconds, MM:SS, or HH:MM:SS). Example: --end-time 00:05:00",
    )

    # Step selection
    parser.add_argument(
        "--steps", "-s",
        nargs="+",
        choices=list(STEP_ALIASES.keys()),
        help="Run only specific step(s). Examples:\n  --steps clean\n  --steps chapters dubbing\n  --steps youtube",
    )
    parser.add_argument(
        "--from-step",
        choices=list(STEP_ALIASES.keys()),
        help="Run starting from a specific step onwards. Example:\n  --from-step dubbing",
    )
    parser.add_argument(
        "--clean-video",
        default=None,
        help="Optional path to an already-cleaned video when starting from stage 2, 3, or 4.",
    )

    # Granular skips
    parser.add_argument("--skip-clean", action="store_true", help="Explicitly skip ad and buffer removal")
    parser.add_argument("--skip-chapters", action="store_true", help="Explicitly skip chapter generation")
    parser.add_argument("--skip-dub", action="store_true", help="Explicitly skip multi-language dubbing")
    parser.add_argument("--skip-youtube", "--skip-publish", action="store_true", help="Explicitly skip YouTube upload")

    # YouTube upload activation (SKIPPED BY DEFAULT)
    parser.add_argument(
        "--upload-youtube", "--publish-youtube",
        action="store_true",
        default=False,
        help="Explicitly enable YouTube video & captions upload (default: False)",
    )
    parser.add_argument("--privacy", default="unlisted", choices=["public", "private", "unlisted"], help="YouTube privacy status (default: unlisted)")
    parser.add_argument("--title", default=None, help="Custom YouTube video title")

    args = parser.parse_args()

    # Serve mode: enables web UI triggers at http://localhost:4200
    if args.serve:
        if not PREFECT_AVAILABLE:
            print("❌ Prefect is required for --serve. Install with: pip install prefect")
            sys.exit(1)
        print("=" * 65)
        print("🌐 Serving flow to Prefect UI at http://localhost:4200 ...")
        print("   1. Open http://localhost:4200 -> Deployments")
        print("   2. Click 'recorded-video-pipeline' -> Click 'Run' -> 'Custom run'")
        print("   3. Enter your video path and parameters in the web UI, then click Submit!")
        print("=" * 65)
        recorded_video_pipeline.serve(
            name="recorded-video-pipeline",
            tags=["video", "parliament"],
            parameters={
                "input_video": "clips/lok_original_video.mkv",
                "target_langs": ["hi", "te", "en"],
                "upload_youtube": False,
            },
        )
        return

    if not args.input:
        parser.error("--input / -i is required (unless using --serve).")

    recorded_video_pipeline(
        input_video=args.input,
        target_langs=args.langs,
        output_dir=args.output_dir,
        steps=args.steps,
        from_step=args.from_step,
        clean_video_override=args.clean_video,
        skip_clean=args.skip_clean,
        skip_chapters=args.skip_chapters,
        skip_dub=args.skip_dub,
        upload_youtube=args.upload_youtube and not (args.skip_youtube or getattr(args, "skip_publish", False)),
        privacy_status=args.privacy,
        video_title=args.title,
        start_time=args.start_time,
        end_time=args.end_time,
    )


if __name__ == "__main__":
    main()
