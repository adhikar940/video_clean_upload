import os
import cv2
import numpy as np
from paddleocr import PaddleOCR

class VideoProcessing:
    def __init__(self, video_path, chunk_time=30, search_str="LIVE", output_dir="output"):
        self.video_path = video_path
        self.chunk_time = chunk_time
        self.search_str = search_str
        self.output_dir = output_dir
        self.ocr = PaddleOCR(use_angle_cls=True, lang="en")

    def process_video(self):
        if not os.path.exists(self.output_dir):
            os.makedirs(self.output_dir)

        cap = cv2.VideoCapture(self.video_path)
        fps = cap.get(cv2.CAP_PROP_FPS)
        frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        duration = frame_count / fps

        print(f"Video duration: {duration} seconds")
        print(f"Processing video in chunks of {self.chunk_time} seconds")

        for start in np.arange(0, duration, self.chunk_time):
            end = min(start + self.chunk_time, duration)
            print(f"Processing chunk from {start} to {end} seconds")
            self.process_chunk(start, end, fps)

        cap.release()

    def process_chunk(self, start, end, fps):
        cap = cv2.VideoCapture(self.video_path)
        cap.set(cv2.CAP_PROP_POS_MSEC, start * 1000)

        frames = []
        while cap.get(cv2.CAP_PROP_POS_MSEC) < end * 1000:
            ret, frame = cap.read()
            if not ret:
                break
            frames.append(frame)

        self.perform_ocr(frames, start)

    def perform_ocr(self, frames, timestamp):
        results = self.ocr.ocr(frames, cls=True)
        for i, (frame, result) in enumerate(zip(frames, results)):
            self.draw_results(frame, result, timestamp, i)

    def draw_results(self, frame, result, timestamp, frame_index):
        for line in result:
            for word_info in line:
                text = word_info[-1]
                if self.search_str in text:
                    print(f"Found '{self.search_str}' in frame {frame_index} at timestamp {timestamp} seconds")
                    self.save_frame(frame, timestamp, frame_index)

    def save_frame(self, frame, timestamp, frame_index):
        output_path = os.path.join(self.output_dir, f"frame_{int(timestamp)}_{frame_index}.jpg")
        cv2.imwrite(output_path, frame)
        print(f"Saved frame to {output_path}")

if __name__ == "__main__":
    # import argparse

    # parser = argparse.ArgumentParser(description="Process video for 'LIVE' chunks using PaddleOCR.")
    # parser.add_argument("video_path", help="Path to the input video file")
    # parser.add_argument("--chunk_time", type=int, default=30, help="Chunk duration in seconds (default: 30)")
    # parser.add_argument("--search_str", type=str, default="LIVE", help="String to search in video frames (default: 'LIVE')")
    # parser.add_argument("--output_dir", type=str, default="output", help="Directory to save output files (default: 'output')")
    # args = parser.parse_args()

    vp = VideoProcessing(
        video_path=args.video_path,
        chunk_time=args.chunk_time,
        search_str=args.search_str,
        output_dir=args.output_dir
    )
    vp.process_video()