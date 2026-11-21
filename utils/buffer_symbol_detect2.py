import cv2
import numpy as np


def detect_partial_spinner(frame, roi, brightness_threshold=160, min_circularity=0.4, min_area=50):
    x1, y1, x2, y2 = roi
    roi_frame = frame[y1:y2, x1:x2]

    # Optional: Brightness check (if spinner is bright)
    gray = cv2.cvtColor(roi_frame, cv2.COLOR_BGR2GRAY)
    avg_brightness = gray.mean()
    if avg_brightness < brightness_threshold:
        return False

    # Edge detection
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    edges = cv2.Canny(blurred, 50, 150)

    # Find contours
    contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    for cnt in contours:
        area = cv2.contourArea(cnt)
        if area < min_area:
            continue

        perimeter = cv2.arcLength(cnt, True)
        if perimeter == 0:
            continue

        circularity = 4 * np.pi * (area / (perimeter ** 2))
        if circularity > min_circularity:
            return True

    return False

def detect_buffer_symbol_intervals(
    video_path: str,
    roi: tuple,
    brightness_threshold: float = 160.0,
    min_circularity: float = 0.4,
    min_area: int = 50,
    smoothing_frames: int = 15,
):
    x1, y1, x2, y2 = roi
    cap = cv2.VideoCapture(video_path)
    fps = cap.get(cv2.CAP_PROP_FPS)

    history = []
    current_state = False
    interval_start = None
    buffer_symbol_found = []
    frame_no = 0

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        frame_no += 1
        current_time = frame_no / fps

        spinner_detected = detect_partial_spinner(
            frame, roi, brightness_threshold, min_circularity, min_area
        )
        history.append(int(spinner_detected))

        if len(history) > smoothing_frames:
            history.pop(0)

        stable_detected = sum(history) > len(history) * 0.6

        if stable_detected and not current_state:
            current_state = True
            interval_start = current_time
        elif not stable_detected and current_state:
            current_state = False
            buffer_symbol_found.append((interval_start, current_time))
            interval_start = None

    if current_state and interval_start is not None:
        buffer_symbol_found.append((interval_start, frame_no / fps))

    cap.release()
    return buffer_symbol_found

if __name__ == "__main__":
    roi = (455, 254, 789, 486)
    video_path = "clips/buffer_video.mp4"
    buffer_symbol_intervals = detect_buffer_symbol_intervals(
        video_path=video_path,
        roi=roi
    )
    
    print(f"✅ Found {len(buffer_symbol_intervals)} buffer intervals (raw):")