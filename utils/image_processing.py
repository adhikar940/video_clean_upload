import cv2
from utils.ocrprocessing import OCRProcessing


class ImageProcessing:
    def __init__(self, default_lang='en'):
        self.ocr_processor = OCRProcessing(default_lang=default_lang)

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


if __name__ == "__main__":
    image_path = "/run/media/mohan/mn/adhikar/adhikar-docker-compose/video_clean_upload/clips/live_detect_image.png"  # Replace with your image path
    image = cv2.imread(image_path)
    if image is None:
        raise FileNotFoundError(f"Unable to read image: {image_path}")

    processor = ImageProcessing(default_lang="en")
    result = processor.live_detect(image)
    print(f"live_detect result: {result}")
