import os
import cv2
from datetime import datetime
from utils.ocrprocessing import OCRProcessing


class VideoProcessing:
    def __init__(self, video_path):
        self.video_path = video_path
        self.ocr_processor = OCRProcessing(default_lang='en')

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
        return False

    def process_chunk(self, frame):
        #stream_result = self.stream_symbol_detect(frame)
        live_result = self.live_detect(frame)
        #lok_result = self.lok_rajya_detect(frame)
        # print(
        #     f"Frame processing: stream_symbol_detect={stream_result}, "
        #     f"live_detect={live_result}, lok_rajya_detect={lok_result}"
        # )
        pass
    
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

    def select_and_display_roi(self, frame=None, window_name="Draw required area"):
        """Interactively select a square ROI from a frame or video.

        Example:
            vp = VideoProcessing("/path/to/video.mp4")
            roi = vp.select_and_display_roi()
            print(roi)
        """
        if frame is None:
            cap = cv2.VideoCapture(self.video_path)
            success, frame = cap.read()
            cap.release()
            if not success:
                raise ValueError(f"Unable to read video: {self.video_path}")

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
    buffer_video = "buffer_video.mp4"
    video_path= "/run/media/mohan/mn/adhikar/adhikar-docker-compose/video_clean_upload/clips/"
    video_path= video_path+buffer_video
    vp = VideoProcessing(video_path=video_path)
    
    roi = vp.select_and_display_roi()
    # print(roi)

    #vp.process_video()
    