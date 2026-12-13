import os
import re
import csv
import cv2
from datetime import datetime
from utils.ocrprocessing import OCRProcessing
from utils.lang_translate import is_english_text


class VideoProcessing:
    def __init__(self, video_path, output_dir=None):
        self.video_path = video_path
        self.ocr_processor = OCRProcessing(default_lang='en')
        self.output_dir = output_dir
        self._seen_records = set()

    def process_video(self):
        timestamp_folder = datetime.now().strftime("%d%d%m%Y%H%M%S")
        output_dir = os.path.join("output", timestamp_folder)
        os.makedirs(output_dir, exist_ok=True)

        cap = cv2.VideoCapture(self.video_path)
        fps = cap.get(cv2.CAP_PROP_FPS)
        frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        duration = frame_count / fps if fps else 0

        print(f"Video duration: {duration} seconds")
        print("Processing video frame by frame")

        while True:
            ret, frame = cap.read()
            if not ret:
                break

            timestamp = cap.get(cv2.CAP_PROP_POS_MSEC) / 1000.0
            print(f"Processing frame at {timestamp:.2f} seconds")
            self.process_chunk(frame)

        cap.release()

    def stream_symbol_detect(self, frame):
        return False

    def live_detect(self, frame):
        # ROI bounding box parameters: {'x': 1094, 'y': 0, 'width': 186, 'height': 186}
        x, y, w, h = 1094, 0, 186, 186
        h_frame, w_frame = frame.shape[:2]

        # Crop frame to ROI safely
        roi_frame = frame[max(0, y):min(h_frame, y + h), max(0, x):min(w_frame, x + w)]
        if roi_frame.size == 0:
            return False

        res = self.ocr_processor.extract_text(roi_frame)
        if res.get("success") and "LIVE" in res.get("text", "").upper():
            return True
        return False

    def lok_rajya_detect(self, frame):
        # ROI bounding box parameters: {'x': 30, 'y': 647, 'width': 257, 'height': 257}
        x, y, w, h = 30, 647, 257, 257
        h_frame, w_frame = frame.shape[:2]

        # Crop frame to ROI safely
        roi_frame = frame[max(0, y):min(h_frame, y + h), max(0, x):min(w_frame, x + w)]
        if roi_frame.size == 0:
            return False

        res = self.ocr_processor.extract_text(roi_frame)
        if not res.get("success"):
            return False

        raw_text = res.get("text", "")
        text_lower = raw_text.lower()
        cleaned_text = re.sub(r'[\s_\-\.\,\:\;\|/]+', '', text_lower)

        is_lok = (
            "loksabha" in cleaned_text
            or "लोकसभा" in cleaned_text
            or ("lok" in text_lower and "sabha" in text_lower)
            or ("लोक" in raw_text and "सभा" in raw_text)
        )

        is_rajya = (
            "rajyasabha" in cleaned_text
            or "राज्यसभा" in cleaned_text
            or ("rajya" in text_lower and "sabha" in text_lower)
            or ("राज्य" in raw_text and "सभा" in raw_text)
        )

        if is_lok and not is_rajya:
            return "loksabha"
        elif is_rajya and not is_lok:
            return "rajyasabha"        

        return False


    def _append_to_csv(self, csv_filename, fieldnames, row_dict, output_dir=None):
        """Append a row to the specified CSV file with headers if the file is new."""
        target_dir = output_dir if output_dir is not None else getattr(self, "output_dir", None)
        if target_dir and target_dir != ".":
            os.makedirs(target_dir, exist_ok=True)
            csv_path = os.path.join(target_dir, csv_filename)
        else:
            csv_path = csv_filename

        record_key = (csv_filename, tuple(sorted(row_dict.items())))
        if hasattr(self, "_seen_records") and record_key in self._seen_records:
            return csv_path

        file_exists = os.path.exists(csv_path) and os.path.getsize(csv_path) > 0
        with open(csv_path, mode="a", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            if not file_exists:
                writer.writeheader()
            writer.writerow(row_dict)

        if hasattr(self, "_seen_records"):
            self._seen_records.add(record_key)

        print(f"Added row to {csv_path}: {row_dict}")
        return csv_path

    def lok_rajya_mp_details(self, frame, output_dir=None):
        """
        Extract MP / Minister details from frame ROI {'x': 7, 'y': 526, 'width': 819, 'height': 819}.

        Rules:
        - Only stores to CSV if the text is English; otherwise ignores.
        - Must have at least one comma in text.
        - 1 comma -> Minister data -> minister_details.csv (cols: minister, ministry)
        - 2 or more commas:
          - If text after last comma ends with brackets '(...)' -> Lok Sabha MP -> lok_mp_details.csv (cols: mpname, party, constituency, state)
          - Otherwise -> Rajya Sabha MP -> rajya_mp_details.csv (cols: mpname, party, state)
        """
        # Selected ROI bounding box parameters: {'x': 7, 'y': 526, 'width': 819, 'height': 819}
        x, y, w, h = 7, 526, 819, 819
        h_frame, w_frame = frame.shape[:2]

        # Crop frame to ROI safely
        roi_frame = frame[max(0, y):min(h_frame, y + h), max(0, x):min(w_frame, x + w)]
        if roi_frame.size == 0:
            return None

        res = self.ocr_processor.extract_text(roi_frame)
        if not res.get("success"):
            return None

        candidates = []
        if res.get("details"):
            for item in res["details"]:
                txt = item.get("text", "").strip()
                if txt:
                    candidates.append(txt)

        if not candidates and res.get("text"):
            candidates = [line.strip() for line in res.get("text", "").splitlines() if line.strip()]

        detected_records = []

        for candidate in candidates:
            # If text is not English, ignore
            if not is_english_text(candidate):
                continue

            norm_text = candidate.replace('，', ',').replace('、', ',').strip()
            if ',' not in norm_text:
                continue

            parts = [p.strip() for p in norm_text.split(',') if p.strip()]
            if len(parts) < 2:
                continue

            if len(parts) == 2:
                # 1 comma -> Minister details (minister, ministry)
                minister = parts[0]
                ministry = parts[1]

                if not (is_english_text(minister) and is_english_text(ministry)):
                    continue

                row_dict = {
                    "minister": minister,
                    "ministry": ministry
                }
                csv_path = self._append_to_csv(
                    "minister_details.csv",
                    fieldnames=["minister", "ministry"],
                    row_dict=row_dict,
                    output_dir=output_dir
                )
                detected_records.append({
                    "type": "minister",
                    "csv": csv_path,
                    "data": row_dict
                })

            else:
                # 2 or more commas -> Lok Sabha or Rajya Sabha MP details
                mpname = parts[0]
                party = parts[1]
                last_part = ', '.join(parts[2:]).strip()

                # Check for brackets at the end e.g. Constituency (State)
                bracket_match = re.search(r'^(.*?)\s*[\(\（]([^\)\）]+)[\)\）]\s*$', last_part)
                if bracket_match:
                    # Lok Sabha MP: mpname, party, constituency (state)
                    constituency = bracket_match.group(1).strip()
                    state = bracket_match.group(2).strip()

                    if not (is_english_text(mpname) and is_english_text(party) and is_english_text(constituency) and is_english_text(state)):
                        continue

                    row_dict = {
                        "mpname": mpname,
                        "party": party,
                        "constituency": constituency,
                        "state": state
                    }
                    csv_path = self._append_to_csv(
                        "lok_mp_details.csv",
                        fieldnames=["mpname", "party", "constituency", "state"],
                        row_dict=row_dict,
                        output_dir=output_dir
                    )
                    detected_records.append({
                        "type": "lok",
                        "csv": csv_path,
                        "data": row_dict
                    })
                else:
                    # Rajya Sabha MP: mpname, party, state
                    state = last_part

                    if not (is_english_text(mpname) and is_english_text(party) and is_english_text(state)):
                        continue

                    row_dict = {
                        "mpname": mpname,
                        "party": party,
                        "state": state
                    }
                    csv_path = self._append_to_csv(
                        "rajya_mp_details.csv",
                        fieldnames=["mpname", "party", "state"],
                        row_dict=row_dict,
                        output_dir=output_dir
                    )
                    detected_records.append({
                        "type": "rajya",
                        "csv": csv_path,
                        "data": row_dict
                    })

        return detected_records if detected_records else None

    def process_chunk(self, frame):
        #stream_result = self.stream_symbol_detect(frame)
        live_result = self.live_detect(frame)
        lok_rajya_detect = self.lok_rajya_detect(frame)
        mp_details = self.lok_rajya_mp_details(frame)
        # print(
        #     f"Frame processing: stream_symbol_detect={stream_result}, "
        #     f"live_detect={live_result}, lok_rajya_detect={lok_result}, mp_details={mp_details}"
        # )
        return {
            "live": live_result,
            "house": lok_rajya_detect,
            "mp_details": mp_details
        }

    
    def draw_results(self, frame, result, timestamp, frame_index, search_str, output_dir):
        for line in result:
            for word_info in line:
                text = word_info[-1]
                if search_str in text:
                    bbox = word_info[0] if isinstance(word_info[0], (list, tuple)) else None
                    dims = self.draw_square(frame, bbox)
                    print(
                        f"Found '{search_str}' in frame {frame_index} at timestamp {timestamp} seconds "
                        f"with square dims {dims}"
                    )
                    self.save_frame(frame, timestamp, frame_index, output_dir)

    def draw_square(self, frame, bbox, color=(0, 255, 0), thickness=2):
        if bbox is None:
            raise ValueError("bbox must be a list of 4 points to draw a square")

        xs = [int(point[0]) for point in bbox]
        ys = [int(point[1]) for point in bbox]
        left, top = min(xs), min(ys)
        size = max(max(xs) - left, max(ys) - top)
        right, bottom = left + size, top + size

        cv2.rectangle(frame, (left, top), (right, bottom), color, thickness)
        return {"x": left, "y": top, "width": size, "height": size}

    @staticmethod
    def _parse_timestamp(timestamp):
        """Parse timestamp in seconds (int, float) or formatted string ('HH:MM:SS', 'MM:SS', 'SS') into float seconds."""
        if timestamp is None:
            return None
        if isinstance(timestamp, (int, float)):
            return float(timestamp)
        if isinstance(timestamp, str):
            timestamp = timestamp.strip()
            parts = timestamp.split(":")
            if len(parts) == 3:
                h, m, s = parts
                return int(h) * 3600 + int(m) * 60 + float(s)
            elif len(parts) == 2:
                m, s = parts
                return int(m) * 60 + float(s)
            else:
                return float(parts[0])
        return None

    def select_and_display_roi(self, frame=None, window_name="Draw required area", timestamp=None, **kwargs):
        """Interactively select a square ROI from a frame or video.

        Args:
            frame: Optional numpy ndarray image/frame to select ROI from.
            window_name: Window title for OpenCV ROI selection window.
            timestamp: Specific time in video (in seconds as float/int, or string format
                       e.g. '00:01:30', '01:30', '90') to show that chunk/frame for ROI selection.
            **kwargs: Can also accept 'time' or 'time_sec' as alias for timestamp.

        Example:
            vp = VideoProcessing("/path/to/video.mp4")
            roi = vp.select_and_display_roi(timestamp=15.5)
            # or roi = vp.select_and_display_roi(timestamp="00:01:30")
            print(roi)
        """
        if timestamp is None:
            timestamp = kwargs.get("time", kwargs.get("time_sec", None))

        if frame is None:
            cap = cv2.VideoCapture(self.video_path)
            if not cap.isOpened():
                raise ValueError(f"Unable to open video: {self.video_path}")

            target_sec = self._parse_timestamp(timestamp)
            if target_sec is not None and target_sec > 0:
                cap.set(cv2.CAP_PROP_POS_MSEC, target_sec * 1000.0)

            success, frame = cap.read()
            actual_time = cap.get(cv2.CAP_PROP_POS_MSEC) / 1000.0 if cap.isOpened() else 0.0
            cap.release()

            if not success or frame is None:
                time_info = f" at timestamp {target_sec}s" if target_sec is not None else ""
                raise ValueError(f"Unable to read video frame{time_info}: {self.video_path}")

            if target_sec is not None:
                print(f"Showing video frame at {actual_time:.2f}s for ROI selection")

        x, y, w, h = cv2.selectROI(window_name, frame, showCrosshair=True, fromCenter=False)
        cv2.destroyAllWindows()

        if w == 0 or h == 0:
            raise ValueError("No area drawn.")

        size = max(int(w), int(h))
        dims = {"x": int(x), "y": int(y), "width": size, "height": size}
        print(f"Selected draw dimensions: {dims}")
        return dims

    def save_frame(self, frame, timestamp, frame_index, output_dir):
        output_path = os.path.join(output_dir, f"frame_{int(timestamp)}_{frame_index}.jpg")
        cv2.imwrite(output_path, frame)
        print(f"Saved frame to {output_path}")


if __name__ == "__main__":    
    buffer_video = "2026-03-23 11-21-00.mp4"
    video_path = "/run/media/mohan/mn/adhikar/adhikar-docker-compose/video_clean_upload/clips/"
    video_path = video_path + buffer_video
    vp = VideoProcessing(video_path=video_path)
    
    # 3 min 45 sec (can pass "03:45", "00:03:45", or 225)
    roi = vp.select_and_display_roi(timestamp="03:45")
    print(f"Selected ROI: {roi}")

    # vp.process_video()

    