import cv2


def select_roi(image_path: str) -> tuple[int, int, int, int]:
    """
    Open an image and allow the user to interactively select
    a Region Of Interest (ROI) using the mouse.

    A draggable rectangle will appear on the image. After selecting
    the desired area, press ENTER or SPACE to confirm.

    Args:
        image_path:
            Path to the image file.

    Returns:
        Tuple containing ROI coordinates in the format:

            (x1, y1, x2, y2)

        where:
            x1, y1 -> top-left corner
            x2, y2 -> bottom-right corner

    Example:
        >>> roi = select_roi("frame.jpg")
        >>> print(roi)
        (1695, 72, 1778, 155)

    Notes:
        - Press ENTER or SPACE to accept the selection.
        - Press ESC to cancel.
        - Coordinates can be directly passed to the
          buffer symbol detection function.
    """

    image = cv2.imread(image_path)

    if image is None:
        raise ValueError(
            f"Unable to load image: {image_path}"
        )

    x, y, w, h = cv2.selectROI(
        windowName="Select ROI",
        img=image,
        showCrosshair=True,
        fromCenter=False,
    )

    cv2.destroyAllWindows()

    if w == 0 or h == 0:
        raise ValueError("No ROI selected.")

    return (
        int(x),
        int(y),
        int(x + w),
        int(y + h),
    )

import cv2


def select_roi_from_video(video_path: str) -> tuple[int, int, int, int]:
    """
    Open the first frame of a video and allow the user to
    interactively select a Region Of Interest (ROI).

    Args:
        video_path:
            Path to the video file.

    Returns:
        ROI coordinates as:

            (x1, y1, x2, y2)

    Example:
        >>> roi = select_roi_from_video("recording.mp4")
        >>> print(roi)
        (1695, 72, 1778, 155)
    """

    cap = cv2.VideoCapture(video_path)

    success, frame = cap.read()
    cap.release()

    if not success:
        raise ValueError(
            f"Unable to read video: {video_path}"
        )

    x, y, w, h = cv2.selectROI(
        windowName="Select ROI",
        img=frame,
        showCrosshair=True,
        fromCenter=False,
    )

    cv2.destroyAllWindows()

    if w == 0 or h == 0:
        raise ValueError("No ROI selected.")

    return (
        int(x),
        int(y),
        int(x + w),
        int(y + h),
    )

if __name__ == "__main__":
    video_path = "clips/buffer_video.mp4"
    roi = select_roi_from_video(video_path)
    print(f"Selected ROI: {roi}")