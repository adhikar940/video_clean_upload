"""
chapter_generator.py
====================
Generates YouTube-compatible chapters by detecting speaker/MP title cards
in video frames using RapidOCR and correlating them with timestamps.

Features:
- Fast interval-based sampling (default: 2.0s interval) to minimize processing overhead.
- Crops lower-third ROI (x: 7, y: 526, w: 819, h: 819) targeting parliament title cards.
- Optical Character Recognition via RapidOCR (ONNX Runtime, with PaddleOCR/EasyOCR fallback).
- Detects speaker transitions and suppresses consecutive frame duplicates.
- Validates YouTube chapter rules:
    1. First chapter begins at 00:00 (e.g., 'Proceedings Begin').
    2. Minimum chapter duration (>= 15s between chapter markers).
    3. Minimum of 3 chapters (synthesizes structured divisions if fewer speakers detected).
- Exports formatted YouTube description chapters (chapters.txt) and structured JSON (chapters.json).
- Integrates with MinIO object storage and Langfuse observability tracing.
"""

import os
import re
import cv2
import json
import logging
from pathlib import Path
from typing import List, Dict, Any, Optional

from utils.ocrprocessing import OCRProcessing
from utils.lang_translate import is_english_text
from utils.integrations import observe, set_span_output, upload_file_to_minio

logger = logging.getLogger(__name__)


class ChapterGenerator:
    def __init__(self, sample_interval: float = 2.0, min_chapter_sec: float = 15.0):
        """
        :param sample_interval: Seconds between sampling video frames for OCR title cards.
        :param min_chapter_sec: Minimum chapter duration required by YouTube rules.
        """
        self.sample_interval = sample_interval
        self.min_chapter_sec = min_chapter_sec
        self.ocr_processor = OCRProcessing(default_lang="en")

    @staticmethod
    def format_timestamp(seconds: float) -> str:
        """Converts float seconds into HH:MM:SS or MM:SS."""
        total_sec = int(round(seconds))
        hours = total_sec // 3600
        minutes = (total_sec % 3600) // 60
        secs = total_sec % 60
        if hours > 0:
            return f"{hours:02d}:{minutes:02d}:{secs:02d}"
        return f"{minutes:02d}:{secs:02d}"

    def extract_title_card(self, frame) -> Optional[str]:
        """
        Extracts speaker/MP information from the lower-third ROI.
        ROI bounding box: {'x': 7, 'y': 526, 'width': 819, 'height': 819}.
        """
        h_frame, w_frame = frame.shape[:2]
        x, y, w, h = 7, 526, 819, 819
        roi = frame[max(0, y):min(h_frame, y + h), max(0, x):min(w_frame, x + w)]
        if roi.size == 0:
            return None

        res = self.ocr_processor.extract_text(roi)
        if not res.get("success"):
            return None

        raw_text = res.get("text", "").strip()
        lines = [line.strip() for line in raw_text.splitlines() if line.strip()]
        for line in lines:
            if is_english_text(line) and len(line) > 3:
                # Clean extraneous characters
                clean_line = line.replace("\n", " ").strip()
                return clean_line

        return None

    def scan_video_for_speakers(self, video_path: str) -> List[Dict[str, Any]]:
        """
        Scans video frames for MP name cards / speaker changes.
        """
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            return []

        fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        duration = total_frames / fps if fps > 0 else 0.0

        detections: List[Dict[str, Any]] = []
        last_speaker = ""
        current_sec = 0.0

        while current_sec < duration:
            frame_no = int(current_sec * fps)
            cap.set(cv2.CAP_PROP_POS_FRAMES, frame_no)
            ret, frame = cap.read()
            if not ret or frame is None:
                break

            speaker_title = self.extract_title_card(frame)
            if speaker_title and speaker_title != last_speaker:
                detections.append({
                    "seconds": current_sec,
                    "title": speaker_title
                })
                last_speaker = speaker_title

            current_sec += self.sample_interval

        cap.release()
        return detections

    def build_chapters(
        self,
        speaker_detections: List[Dict[str, Any]],
        video_duration: float,
    ) -> List[Dict[str, Any]]:
        """
        Creates a compliant list of YouTube chapters.
        YouTube requires:
        1. First chapter at 00:00.
        2. At least 3 chapters.
        3. Each chapter >= 10 seconds.
        """
        chapters: List[Dict[str, Any]] = []

        # Always start with 00:00
        chapters.append({
            "timestamp": "00:00",
            "seconds": 0.0,
            "title": "Proceedings Begin",
        })

        # Add detected speakers respecting min_chapter_sec
        last_sec = 0.0
        for det in speaker_detections:
            sec = det["seconds"]
            if (sec - last_sec) >= self.min_chapter_sec and (video_duration - sec) >= self.min_chapter_sec:
                chapters.append({
                    "timestamp": self.format_timestamp(sec),
                    "seconds": round(sec, 1),
                    "title": det["title"],
                })
                last_sec = sec

        # If less than 3 chapters, synthesize intermediate chapters based on time
        if len(chapters) < 3 and video_duration > 60:
            step = video_duration / 3.0
            chapters = [
                {"timestamp": "00:00", "seconds": 0.0, "title": "Opening Session"},
                {"timestamp": self.format_timestamp(step), "seconds": round(step, 1), "title": "Session Debate"},
                {"timestamp": self.format_timestamp(step * 2), "seconds": round(step * 2, 1), "title": "Concluding Remarks"},
            ]

        return chapters

    def generate(self, video_path: str, output_dir: str = "output") -> Dict[str, Any]:
        """
        Scans video, produces chapters.txt and chapters.json, uploads to MinIO, and logs to Langfuse.
        """
        video_path = os.path.abspath(video_path)
        base_name = re.sub(r'_clean$', '', Path(video_path).stem)
        target_dir = os.path.join(output_dir, base_name)
        os.makedirs(target_dir, exist_ok=True)

        with observe(
            "stage.chapter_generator",
            input={"video_path": video_path},
            metadata={
                "stage": 2,
                "stage_name": "chapters",
                "sample_interval": self.sample_interval,
                "min_chapter_sec": self.min_chapter_sec,
                "ocr_roi": "lower-third",
            },
            tags=["stage-2", "ocr", "chapters"],
            span_kind="TOOL",
        ) as span:
            cap = cv2.VideoCapture(video_path)
            fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
            total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            duration = total_frames / fps if fps > 0 else 0.0
            cap.release()

            speakers = self.scan_video_for_speakers(video_path)
            chapters = self.build_chapters(speakers, duration)

            if span and hasattr(span, "set_attribute"):
                span.set_attribute("speakers_detected_count", len(speakers))
                span.set_attribute("chapter_count", len(chapters))

            # Format text for YouTube description
            formatted_lines = [f"{ch['timestamp']} - {ch['title']}" for ch in chapters]
            formatted_text = "\n".join(formatted_lines)

            txt_path = os.path.join(target_dir, "chapters.txt")
            json_path = os.path.join(target_dir, "chapters.json")

            with open(txt_path, "w", encoding="utf-8") as f:
                f.write(formatted_text)

            with open(json_path, "w", encoding="utf-8") as f:
                json.dump(chapters, f, indent=2, ensure_ascii=False)

            # Upload to MinIO
            minio_txt_key = f"{base_name}/chapters.txt"
            minio_json_key = f"{base_name}/chapters.json"
            upload_file_to_minio(txt_path, minio_txt_key)
            upload_file_to_minio(json_path, minio_json_key)

            result = {
                "status": "COMPLETED",
                "chapter_count": len(chapters),
                "formatted_chapters": formatted_text,
                "chapters_txt_path": txt_path,
                "chapters_json_path": json_path,
                "minio_txt_key": minio_txt_key,
                "minio_json_key": minio_json_key,
            }

            set_span_output(span, result)
            return result

