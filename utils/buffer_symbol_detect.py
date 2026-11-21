import cv2
import os
import sys
from typing import List, Tuple
from ffmpeg_util import cut_media, merge_media


def create_complementary_intervals(total_duration, buffer_intervals):
    """
    Given buffer intervals, return the complementary intervals (non-buffer parts).
    
    Args:
        total_duration: Total video duration in seconds
        buffer_intervals: List of (start, end) tuples for buffer parts
    
    Returns:
        List of (start, end) tuples for non-buffer parts
    """
    if not buffer_intervals:
        return [(0, total_duration)]
    
    complementary = []
    sorted_intervals = sorted(buffer_intervals)
    
    if sorted_intervals[0][0] > 0:
        complementary.append((0, sorted_intervals[0][0]))
    
    for i in range(len(sorted_intervals) - 1):
        gap_start = sorted_intervals[i][1]
        gap_end = sorted_intervals[i + 1][0]
        if gap_start < gap_end:
            complementary.append((gap_start, gap_end))
    
    if sorted_intervals[-1][1] < total_duration:
        complementary.append((sorted_intervals[-1][1], total_duration))
    
    return complementary


def seconds_to_timestamp(seconds):
    """Convert seconds to HH:MM:SS.mmm format for ffmpeg precision"""
    hours = int(seconds // 3600)
    minutes = int((seconds % 3600) // 60)
    secs = seconds % 60
    return f"{hours:02d}:{minutes:02d}:{secs:06.3f}"


def detect_buffer_symbol_intervals(
    video_path: str,
    roi: tuple,
    brightness_threshold: float = 160.0,
    smoothing_frames: int = 15,
):
    """
    Detect buffer symbol intervals by analyzing average brightness of ROI.
    
    Args:
        video_path: Input video path

        roi:
            (x1, y1, x2, y2) - Region of interest

        brightness_threshold:
            Average grayscale brightness threshold.
            Frames with mean > threshold are considered buffer
            (default 160 - empirically chosen for white spinners)

        smoothing_frames:
            Consecutive frame window used
            to stabilize detection

    Returns:
        [
            (start_sec, end_sec),
            (start_sec, end_sec),
            ...
        ]
    """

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

        roi_frame = frame[y1:y2, x1:x2]

        gray = cv2.cvtColor(
            roi_frame,
            cv2.COLOR_BGR2GRAY
        )

        # Use average brightness instead of pixel count
        avg_brightness = gray.mean()
        
        detected = avg_brightness > brightness_threshold

        history.append(int(detected))

        if len(history) > smoothing_frames:
            history.pop(0)

        stable_detected = (
            sum(history)
            > len(history) * 0.6
        )

        current_time = frame_no / fps

        if stable_detected and not current_state:

            current_state = True
            interval_start = current_time

        elif not stable_detected and current_state:

            current_state = False

            buffer_symbol_found.append(
                (
                    interval_start,
                    current_time
                )
            )

            interval_start = None    
    if current_state and interval_start is not None:

        buffer_symbol_found.append(
            (
                interval_start,
                frame_no / fps
            )
        )

    cap.release()

    return buffer_symbol_found


if __name__ == "__main__":
    roi = (455, 254, 789, 486)
    
    buffer_symbol_intervals = detect_buffer_symbol_intervals(
        video_path=video_path,
        roi=roi,
        brightness_threshold=130.0,  # Lowered threshold to catch later buffers
        smoothing_frames=15,
    )
    
    print(f"✅ Found {len(buffer_symbol_intervals)} buffer intervals (raw):")
    import pdb;pdb.set_trace()

    video_path = "clips/buffer_video.mp4"
    output_dir = "output"
    
    os.makedirs(output_dir, exist_ok=True)
    
    # Get video duration first
    print("📹 Reading video metadata...")
    cap = cv2.VideoCapture(video_path)
    fps = cap.get(cv2.CAP_PROP_FPS)
    frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    total_duration = frame_count / fps
    cap.release()
    
    print(f"📹 Video duration: {seconds_to_timestamp(total_duration)} (FPS: {fps}, Frames: {frame_count})")
    
    # Detect buffer intervals
    print("\n🔍 Detecting buffer symbol intervals...")
    for i, (start, end) in enumerate(buffer_symbol_intervals, 1):
        duration = end - start
        print(f"   {i}. {seconds_to_timestamp(start)} - {seconds_to_timestamp(end)} ({duration:.2f}s)")
    
    # Create complementary intervals (non-buffer parts)
    non_buffer_intervals = create_complementary_intervals(total_duration, buffer_symbol_intervals)
    
    print(f"\n📍 Non-buffer intervals ({len(non_buffer_intervals)} segments):")
    for i, (start, end) in enumerate(non_buffer_intervals, 1):
        duration = end - start
        print(f"   {i}. {seconds_to_timestamp(start)} - {seconds_to_timestamp(end)} ({duration:.2f}s)")
    
    # Convert intervals to timestamp tuples for ffmpeg, filtering out invalid segments
    non_buffer_segments = [
        (seconds_to_timestamp(start), seconds_to_timestamp(end))
        for start, end in non_buffer_intervals
        if end > start  # Only include segments with positive duration
    ]
    
    buffer_segments = [
        (seconds_to_timestamp(start), seconds_to_timestamp(end))
        for start, end in buffer_symbol_intervals
        if end > start  # Only include segments with positive duration
    ]
    
    print(f"\n✂️  Valid segments for ffmpeg:")
    print(f"   Non-buffer segments: {len(non_buffer_segments)}")
    print(f"   Buffer segments: {len(buffer_segments)}")
    
    # Video 1: WITHOUT buffer symbols
    print("\n" + "="*60)
    print("📹 CREATING VIDEO WITHOUT BUFFER SYMBOLS")
    print("="*60)
    
    if non_buffer_segments:
        print(f"✂️  Cutting {len(non_buffer_segments)} non-buffer segments...")
        try:
            non_buffer_clips = cut_media(
                input_file=video_path,
                segments=non_buffer_segments,
                output_dir=output_dir,
                prefix="non_buffer"
            )
            
            print(f"✅ Created {len(non_buffer_clips)} non-buffer clips")
            
            if len(non_buffer_clips) > 1:
                print("🔗 Merging non-buffer segments...")
                video_without_buffer = os.path.join(output_dir, "video_without_buffer.mp4")
                merge_media(non_buffer_clips, video_without_buffer)
                print(f"✅ Created: {video_without_buffer}")
            elif len(non_buffer_clips) == 1:
                video_without_buffer = non_buffer_clips[0]
                print(f"✅ Video ready (single segment): {video_without_buffer}")
        except Exception as e:
            print(f"❌ Error creating video without buffer: {e}")
    else:
        print("⚠️  No valid non-buffer segments found!")
    
    # Video 2: WITH ONLY buffer symbols
    print("\n" + "="*60)
    print("📹 CREATING VIDEO WITH ONLY BUFFER SYMBOLS")
    print("="*60)
    
    if buffer_segments:
        print(f"✂️  Cutting {len(buffer_segments)} buffer segments...")
        try:
            buffer_clips = cut_media(
                input_file=video_path,
                segments=buffer_segments,
                output_dir=output_dir,
                prefix="buffer"
            )
            
            print(f"✅ Created {len(buffer_clips)} buffer clips")
            
            if len(buffer_clips) > 1:
                print("🔗 Merging buffer segments...")
                video_only_buffer = os.path.join(output_dir, "video_only_buffer.mp4")
                merge_media(buffer_clips, video_only_buffer)
                print(f"✅ Created: {video_only_buffer}")
            elif len(buffer_clips) == 1:
                video_only_buffer = buffer_clips[0]
                print(f"✅ Video ready (single segment): {video_only_buffer}")
        except Exception as e:
            print(f"❌ Error creating buffer video: {e}")
    else:
        print("⚠️  No valid buffer intervals detected!")
    
    # Summary
    print("\n" + "="*60)
    print("📊 SUMMARY")
    print("="*60)
    print(f"✅ Video without buffer: output/video_without_buffer.mp4")
    print(f"✅ Video with buffer only: output/video_only_buffer.mp4")
    print("="*60)