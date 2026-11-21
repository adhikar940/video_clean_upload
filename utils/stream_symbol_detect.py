"""
Stream / buffering symbol detector.

The symbol is a thick, white, partial ring ("C" shaped loading spinner)
that appears on top of a mostly dark/wood background. The main challenge
is that other bright white objects (a sleeve, a mirror reflection, paper,
etc.) can appear in the same crop and even touch the ring, so simple
"is there white in this crop" thresholding is not enough, and even
connected-component analysis can fail when the ring visually touches
another white object with no gap between them.

Strategy
--------
1. Isolate near-white pixels (low saturation, high value in HSV) into a
   binary mask. Wood, skin, and shirt fabric mostly fall outside this
   range, while the pure-white ring falls inside it.
2. Run a Hough Circle transform *on that binary mask* (not on the raw
   grayscale image). This is the key trick: running Hough on the
   grayscale image also lights up round, non-white things like the
   wooden drawer knobs. Running it on the white-only mask means only
   white, circular structures can produce a match - wood-colored knobs
   are invisible to it, and the ring is still detected even when it
   happens to touch another white blob, since Hough works on the
   shape's geometry rather than needing it to be an isolated connected
   component.
3. As a sanity check, verify that a real fraction of the candidate
   circle's circumference is actually white in the mask (this rejects
   spurious low-confidence Hough matches).

This was validated against the 6 sample crops provided
(streamsym1..6.png): frames 1, 3, 6 contain the ring and frames
2, 4, 5 do not - the function below scores all 6 correctly.
"""

import cv2
import numpy as np
from dataclasses import dataclass, field
from typing import Optional, Tuple, List


@dataclass
class DetectionResult:
    detected: bool
    center: Optional[Tuple[int, int]] = None
    radius: float = 0.0
    circumference_white_ratio: float = 0.0
    all_candidates: List[dict] = field(default_factory=list)


def detect_stream_symbol(
    frame: np.ndarray,
    roi: Optional[Tuple[int, int, int, int]] = None,
    sat_thresh: int = 60,
    val_thresh: int = 180,
    min_radius_frac: float = 0.25,
    max_radius_frac: float = 0.55,
    hough_param1: int = 50,
    hough_param2: int = 25,
    min_circumference_white_ratio: float = 0.30,
    debug: bool = False,
) -> DetectionResult:
    """
    Detect whether the stream/buffering symbol (a white ring/arc) is
    present in a frame.

    Parameters
    ----------
    frame : np.ndarray
        BGR image (as read by cv2.imread / cv2.VideoCapture).
    roi : (x, y, w, h), optional
        Region of interest to crop before detection. Pass this in if you
        already know roughly where the symbol shows up on screen - it
        makes detection faster and more robust against unrelated white
        objects elsewhere in the frame. If None, the whole frame is used.
    sat_thresh, val_thresh : int
        HSV thresholds used to isolate "white" pixels. Lower sat_thresh
        and higher val_thresh = stricter definition of white.
    min_radius_frac, max_radius_frac : float
        Expected ring radius, expressed as a fraction of
        min(crop_width, crop_height). Defaults work for a ring that
        roughly fills half the crop; tune to your footage if needed.
    hough_param1, hough_param2 : int
        Passed straight to cv2.HoughCircles (edge threshold and
        accumulator threshold). Lower hough_param2 = more permissive.
    min_circumference_white_ratio : float
        After Hough proposes a circle, we sample points around its
        circumference and require at least this fraction of them to be
        white in the mask. Filters out low-confidence Hough matches.
    debug : bool
        If True, all_candidates is populated with every circle Hough
        proposed (even rejected ones), for tuning purposes.

    Returns
    -------
    DetectionResult
    """
    img = frame
    ox, oy = 0, 0
    if roi is not None:
        x, y, w, h = roi
        img = frame[y:y + h, x:x + w]
        ox, oy = x, y

    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    _, s, v = cv2.split(hsv)
    mask = ((s < sat_thresh) & (v > val_thresh)).astype("uint8") * 255
    mask_blur = cv2.GaussianBlur(mask, (5, 5), 0)

    h_img, w_img = mask.shape
    short_side = min(h_img, w_img)
    min_radius = max(5, int(short_side * min_radius_frac))
    max_radius = max(min_radius + 1, int(short_side * max_radius_frac))

    result = DetectionResult(detected=False)

    circles = cv2.HoughCircles(
        mask_blur,
        cv2.HOUGH_GRADIENT,
        dp=1,
        minDist=short_side,  # we only expect one spinner per crop
        param1=hough_param1,
        param2=hough_param2,
        minRadius=min_radius,
        maxRadius=max_radius,
    )

    if circles is None:
        return result

    for cx, cy, r in circles[0]:
        white_ratio = _circumference_white_ratio(mask, cx, cy, r)

        if debug:
            result.all_candidates.append({
                "center": (int(cx) + ox, int(cy) + oy),
                "radius": float(r),
                "circumference_white_ratio": white_ratio,
            })

        if white_ratio >= min_circumference_white_ratio:
            result.detected = True
            result.center = (int(cx) + ox, int(cy) + oy)
            result.radius = float(r)
            result.circumference_white_ratio = white_ratio
            if not debug:
                return result

    return result


def _circumference_white_ratio(
    mask: np.ndarray, cx: float, cy: float, r: float, n_samples: int = 72
) -> float:
    """Fraction of sampled points around a circle that are white in mask."""
    h, w = mask.shape
    hits = 0
    valid = 0
    for k in range(n_samples):
        theta = 2 * np.pi * k / n_samples
        x = int(round(cx + r * np.cos(theta)))
        y = int(round(cy + r * np.sin(theta)))
        if 0 <= x < w and 0 <= y < h:
            valid += 1
            if mask[y, x] > 0:
                hits += 1
    return hits / valid if valid else 0.0


def process_video(
    video_path: str,
    roi: Optional[Tuple[int, int, int, int]] = None,
    sample_every_n_frames: int = 1,
    **detector_kwargs,
) -> List[Tuple[int, bool]]:
    """
    Walk through a video, crop each sampled frame to `roi`, and run
    detect_stream_symbol on it.

    Returns a list of (frame_index, detected) tuples.
    """
    cap = cv2.VideoCapture(video_path)
    results = []
    frame_idx = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if frame_idx % sample_every_n_frames == 0:
            res = detect_stream_symbol(frame, roi=roi, **detector_kwargs)
            results.append((frame_idx, res.detected))
        frame_idx += 1
    cap.release()
    return results


if __name__ == "__main__":
    # Quick self-test against the 6 sample crops.
    expected = {1: True, 2: False, 3: True, 4: False, 5: False, 6: True}
    for i in sorted(expected):
        path = f"/run/media/mohan/mn/adhikar/adhikar-docker-compose/images/stream_symbol_images/streamsym{i}.png"
        frame = cv2.imread(path)
        if frame is None:
            print(f"streamsym{i}.png: could not read")
            continue
        res = detect_stream_symbol(frame, debug=True)
        status = "OK" if res.detected == expected[i] else "MISMATCH"
        print(f"streamsym{i}.png -> detected={res.detected} "
              f"(expected {expected[i]}) [{status}] "
              f"center={res.center} radius={res.radius:.1f} "
              f"white_ratio={res.circumference_white_ratio:.2f}")