import cv2
import os
from paddleocr import PaddleOCR
from datetime import timedelta

class VideoProcessing:
    def __init__(self):
        self.ocr = PaddleOCR(use_angle_cls=True, lang='en')

    def process_video(self, video_path, chunk_time=30, search_str="LIVE", output_dir="output"):
        os.makedirs(output_dir, exist_ok=True)
        cap = cv2.VideoCapture(video_path)
        fps = cap.get(cv2.CAP_PROP_FPS)
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        duration = total_frames / fps

        passed_chunks = []
        failed_chunks = []
        timings = []

        chunk_idx = 0
        while True:
            start_sec = chunk_idx * chunk_time
            end_sec = min((chunk_idx + 1) * chunk_time, duration)
            if start_sec >= duration:
                break

            cap.set(cv2.CAP_PROP_POS_MSEC, start_sec * 1000)
            ret, frame = cap.read()
            if not ret:
                break

            # OCR on the first frame of the chunk
            result = self.ocr.ocr(frame, cls=True)
            found = False
            for line in result:
                for word in line:
                    text = word[1][0]
                    if search_str in text:
                        found = True
                        break
                if found:
                    break

            # Save chunk
            chunk_file = os.path.join(output_dir, f"chunk_{chunk_idx}.mp4")
            self._save_chunk(video_path, chunk_file, start_sec, end_sec, fps)
            if found:
                passed_chunks.append(chunk_file)
                timings.append(f"PASSED: {self._format_time(start_sec)} - {self._format_time(end_sec)}")
            else:
                failed_chunks.append(chunk_file)
                timings.append(f"FAILED: {self._format_time(start_sec)} - {self._format_time(end_sec)}")

            chunk_idx += 1

        # Merge videos
        passed_video = os.path.join(output_dir, "passed_chunks.mp4")
        failed_video = os.path.join(output_dir, "failed_chunks.mp4")
        self._merge_videos(passed_chunks, passed_video, fps)
        self._merge_videos(failed_chunks, failed_video, fps)

        # Write timings
        with open(os.path.join(output_dir, "timings.txt"), "w") as f:
            for line in timings:
                f.write(line + "\n")

        cap.release()

    def _save_chunk(self, video_path, out_path, start_sec, end_sec, fps):
        cap = cv2.VideoCapture(video_path)
        cap.set(cv2.CAP_PROP_POS_MSEC, start_sec * 1000)
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        out = cv2.VideoWriter(out_path, fourcc, fps, (width, height))
        frames_to_write = int((end_sec - start_sec) * fps)
        for _ in range(frames_to_write):
            ret, frame = cap.read()
            if not ret:
                break
            out.write(frame)
        out.release()
        cap.release()

    def _merge_videos(self, video_files, output_file, fps):
        if not video_files:
            return
        cap = cv2.VideoCapture(video_files[0])
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        out = cv2.VideoWriter(output_file, fourcc, fps, (width, height))
        for vf in video_files:
            cap = cv2.VideoCapture(vf)
            while True:
                ret, frame = cap.read()
                if not ret:
                    break
                out.write(frame)
            cap.release()
        out.release()

    def _format_time(self, seconds):
        return str(timedelta(seconds=int(seconds)))