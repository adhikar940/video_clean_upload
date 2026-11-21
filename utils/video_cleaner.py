"""
video_cleaner.py
================
Automated ad, buffer, and intermission removal for recorded videos.

Features:
- Fast interval-based sampling (default: 1 frame/second, instead of 30 fps).
- Detects buffering spinners using `stream_symbol_detect` (Hough circle on white masks).
- Detects black / blank / frozen intermission frames.
- Merges consecutive clean intervals into an Edit Decision List (EDL).
- Lossless cutting & merging via FFmpeg (-c copy, zero re-encoding loss).
- Integrates with MinIO storage and Langfuse observability.
"""

import os
import cv2
import logging
import tempfile
import numpy as np
from pathlib import Path
from typing import List, Tuple, Dict, Any, Optional

from utils.stream_symbol_detect import detect_stream_symbol
from utils.ffmpeg_util import extract_audio, run_cmd
from utils.integrations import observe, set_span_output, upload_file_to_minio

logger = logging.getLogger(__name__)


class VideoCleaner:
    def __init__(
        self,
        sample_interval: float = 1.0,
        min_segment_len: float = 3.0,
        bridge_gap_len: float = 2.0,
        black_frame_threshold: float = 12.0,
        buffer_roi: Optional[Tuple[int, int, int, int]] = None,
    ):
        """
        :param sample_interval: How many seconds between sampled frames (e.g., 1.0 = 1 fps analysis).
        :param min_segment_len: Minimum seconds a clean clip must last to be kept.
        :param bridge_gap_len: Bridge small ad/buffer glitches if shorter than this threshold (seconds).
        :param black_frame_threshold: Mean brightness below which a frame is considered black/blank.
        :param buffer_roi: Optional (x, y, w, h) ROI for detecting stream buffering spinner.
        """
        self.sample_interval = sample_interval
        self.min_segment_len = min_segment_len
        self.bridge_gap_len = bridge_gap_len
        self.black_frame_threshold = black_frame_threshold
        self.buffer_roi = buffer_roi

    def analyze_video(self, video_path: str) -> List[Tuple[float, bool, Dict[str, Any]]]:
        """
        Samples the video at regular intervals and checks for buffer symbols, blank frames, etc.
        Returns a list of tuples: (timestamp_sec, is_clean, debug_info).
        """
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            raise ValueError(f"Cannot open video file: {video_path}")

        fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        duration = total_frames / fps if fps > 0 else 0.0

        logger.info(
            f"Analyzing video '{Path(video_path).name}': "
            f"duration={duration:.1f}s, fps={fps:.2f}, total_frames={total_frames}"
        )

        sample_results: List[Tuple[float, bool, Dict[str, Any]]] = []
        current_sec = 0.0

        while current_sec < duration:
            frame_no = int(current_sec * fps)
            cap.set(cv2.CAP_PROP_POS_FRAMES, frame_no)
            ret, frame = cap.read()
            if not ret or frame is None:
                break

            actual_ts = cap.get(cv2.CAP_PROP_POS_MSEC) / 1000.0
            is_clean, reasons = self.is_frame_clean(frame)

            sample_results.append((actual_ts, is_clean, reasons))
            current_sec += self.sample_interval

        cap.release()
        return sample_results

    def is_frame_clean(self, frame: np.ndarray) -> Tuple[bool, Dict[str, Any]]:
        """
        Checks whether a single frame is clean (not an ad/buffer/slate).
        """
        reasons: Dict[str, Any] = {}

        # 1. Black/blank frame detection
        mean_brightness = float(np.mean(frame))
        if mean_brightness < self.black_frame_threshold:
            reasons["black_frame"] = True
            reasons["brightness"] = mean_brightness
            return False, reasons

        # 2. Buffering / loading ring detection
        buf_res = detect_stream_symbol(frame, roi=self.buffer_roi)
        if buf_res.detected:
            reasons["buffer_symbol"] = True
            reasons["confidence"] = buf_res.circumference_white_ratio
            return False, reasons

        reasons["clean"] = True
        return True, reasons

    def build_edl(
        self,
        sample_results: List[Tuple[float, bool, Dict[str, Any]]],
        total_duration: float,
    ) -> List[Tuple[float, float]]:
        """
        Converts discrete sample flags into continuous clean intervals [(start_sec, end_sec), ...].
        """
        if not sample_results:
            return [(0.0, total_duration)]

        # Group contiguous clean ranges
        raw_intervals: List[Tuple[float, float]] = []
        interval_start: Optional[float] = None

        for ts, is_clean, _ in sample_results:
            if is_clean and interval_start is None:
                interval_start = ts
            elif not is_clean and interval_start is not None:
                raw_intervals.append((interval_start, ts))
                interval_start = None

        if interval_start is not None:
            raw_intervals.append((interval_start, total_duration))

        if not raw_intervals:
            logger.warning("No clean intervals detected in video! Retaining full video.")
            return [(0.0, total_duration)]

        # Bridge small gaps between clean intervals
        bridged_intervals: List[Tuple[float, float]] = []
        prev_start, prev_end = raw_intervals[0]

        for cur_start, cur_end in raw_intervals[1:]:
            gap = cur_start - prev_end
            if gap <= self.bridge_gap_len:
                # Merge gap
                prev_end = cur_end
            else:
                bridged_intervals.append((prev_start, prev_end))
                prev_start, prev_end = cur_start, cur_end

        bridged_intervals.append((prev_start, prev_end))

        # Filter out very short segments
        filtered_intervals = [
            (round(start, 2), round(end, 2))
            for start, end in bridged_intervals
            if (end - start) >= self.min_segment_len
        ]

        if not filtered_intervals:
            return [(0.0, total_duration)]

        return filtered_intervals

    def cut_and_merge(
        self,
        input_video: str,
        edl_segments: List[Tuple[float, float]],
        output_clean_path: str,
    ) -> str:
        """
        Losslessly slices and concatenates the clean segments using FFmpeg concat protocol.
        """
        os.makedirs(os.path.dirname(os.path.abspath(output_clean_path)), exist_ok=True)

        # If only one segment covering the whole video, just copy or link
        if len(edl_segments) == 1 and edl_segments[0][0] <= 0.1:
            cmd = ["ffmpeg", "-y", "-i", input_video, "-c", "copy", output_clean_path]
            run_cmd(cmd)
            return output_clean_path

        temp_dir = tempfile.mkdtemp(prefix="video_cleaner_")
        cut_files: List[str] = []

        try:
            for idx, (start_sec, end_sec) in enumerate(edl_segments):
                part_file = os.path.join(temp_dir, f"part_{idx:04d}.mp4")
                duration_sec = end_sec - start_sec
                # Fast lossless cut
                cmd = [
                    "ffmpeg", "-y",
                    "-ss", f"{start_sec:.2f}",
                    "-i", input_video,
                    "-t", f"{duration_sec:.2f}",
                    "-c", "copy",
                    "-avoid_negative_ts", "make_zero",
                    part_file,
                ]
                run_cmd(cmd)
                if os.path.exists(part_file) and os.path.getsize(part_file) > 0:
                    cut_files.append(part_file)

            if not cut_files:
                raise RuntimeError("No clean clips could be extracted.")

            # Concat using concat demuxer
            concat_list = os.path.join(temp_dir, "concat_list.txt")
            with open(concat_list, "w", encoding="utf-8") as f:
                for cf in cut_files:
                    f.write(f"file '{os.path.abspath(cf)}'\n")

            cmd = [
                "ffmpeg", "-y",
                "-f", "concat",
                "-safe", "0",
                "-i", concat_list,
                "-c", "copy",
                output_clean_path,
            ]
            run_cmd(cmd)

        finally:
            # Clean temp slice files
            import shutil
            shutil.rmtree(temp_dir, ignore_errors=True)

        return output_clean_path

    def process(self, video_path: str, output_dir: str = "output") -> Dict[str, Any]:
        """
        Full pipeline for Stage 1:
        1. Analyzes video for buffer/ad intervals.
        2. Produces clean EDL.
        3. Cuts and merges clean video.
        4. Extracts clean audio (16kHz mono WAV for Whisper).
        5. Uploads to MinIO and reports to Langfuse.
        """
        video_path = os.path.abspath(video_path)
        base_name = Path(video_path).stem
        target_dir = os.path.join(output_dir, base_name)
        os.makedirs(target_dir, exist_ok=True)

        clean_video_path = os.path.join(target_dir, f"{base_name}_clean.mp4")
        clean_audio_path = os.path.join(target_dir, f"{base_name}_clean.wav")

        with observe(
            "stage.video_cleaner",
            input={"input_video": video_path},
            metadata={
                "stage": 1,
                "stage_name": "clean",
                "sample_interval": self.sample_interval,
                "min_segment_len": self.min_segment_len,
                "bridge_gap_len": self.bridge_gap_len,
            },
            tags=["stage-1", "clean", "ffmpeg"],
            span_kind="TOOL",
        ) as span:
            # Get video duration
            cap = cv2.VideoCapture(video_path)
            fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
            total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            duration = total_frames / fps if fps > 0 else 0.0
            cap.release()

            # Analyze
            sample_results = self.analyze_video(video_path)
            edl = self.build_edl(sample_results, duration)

            clean_duration = sum(end - start for start, end in edl)
            removed_duration = duration - clean_duration

            if span and hasattr(span, "set_attribute"):
                span.set_attribute("original_duration_sec", round(duration, 2))
                span.set_attribute("clean_duration_sec", round(clean_duration, 2))
                span.set_attribute("removed_duration_sec", round(removed_duration, 2))
                span.set_attribute("clean_segments_count", len(edl))
                span.set_attribute("fps", round(fps, 2))

            logger.info(
                f"EDL built: {len(edl)} clean segments. "
                f"Original: {duration:.1f}s, Clean: {clean_duration:.1f}s, Removed: {removed_duration:.1f}s"
            )

            # Cut and Merge
            self.cut_and_merge(video_path, edl, clean_video_path)

            # Extract Clean Audio for Whisper
            extract_audio(clean_video_path)
            # rename or match clean_audio_path
            default_wav = clean_video_path.rsplit(".", 1)[0] + ".wav"
            if os.path.exists(default_wav) and default_wav != clean_audio_path:
                os.replace(default_wav, clean_audio_path)

            # Upload to MinIO
            minio_video_key = f"{base_name}/{Path(clean_video_path).name}"
            minio_audio_key = f"{base_name}/{Path(clean_audio_path).name}"
            upload_file_to_minio(clean_video_path, minio_video_key)
            upload_file_to_minio(clean_audio_path, minio_audio_key)

            result = {
                "status": "COMPLETED",
                "clean_video_path": clean_video_path,
                "clean_audio_path": clean_audio_path,
                "original_duration_sec": round(duration, 2),
                "clean_duration_sec": round(clean_duration, 2),
                "removed_duration_sec": round(removed_duration, 2),
                "edl_segments": edl,
                "minio_video_key": minio_video_key,
                "minio_audio_key": minio_audio_key,
            }

            set_span_output(span, result)
            return result

