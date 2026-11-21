"""
OBS Auto-Pause on Buffering Detector
=====================================
Monitors a browser/video source for buffering/freeze and
auto-pauses OBS recording, then resumes when stream is live again.

Requirements:
    pip install obsws-python pillow numpy pyautogui mss

Usage:
    python obs_buffer_autopause.py

Config:
    Edit the CONFIG section below before running.
"""

import time
import sys
import threading
import numpy as np
from PIL import ImageGrab, Image
import mss
import mss.tools

# ─── OBS WebSocket (obsws-python) ────────────────────────────────────────────
try:
    import obsws_python as obs
    OBS_AVAILABLE = True
except ImportError:
    print("[WARN] obsws-python not installed. OBS control disabled.")
    print("       Run: pip install obsws-python")
    OBS_AVAILABLE = False

# ══════════════════════════════════════════════════════════════════════════════
#  CONFIG — Edit these before running
# ══════════════════════════════════════════════════════════════════════════════
CONFIG = {
    # OBS WebSocket settings
    "obs_host": "localhost",
    "obs_port": 4455,
    "obs_password": "",          # Leave empty if no password set

    # Monitor index (0 = primary, 1 = second monitor, etc.)
    "monitor_index": 1,           # Change to whichever monitor has the browser

    # Region to watch: (left, top, width, height) in pixels
    # Set to None to auto-use the full monitor
    # Example for a 1920x1080 monitor, center crop: (760, 340, 400, 400)
    "watch_region": None,

    # Detection sensitivity
    "freeze_threshold_seconds": 4,   # Seconds of no change = buffering detected
    "pixel_diff_threshold": 15,      # Pixel diff below this = "no change"
    "sample_interval": 0.5,          # How often to check (seconds)
    "resume_wait_seconds": 3,        # Wait this long after unfreeze before resuming

    # Logging
    "log_events": True,
    "log_file": "obs_autopause.log",
}
# ══════════════════════════════════════════════════════════════════════════════


def log(msg):
    ts = time.strftime("%Y-%m-%d %H:%M:%S")
    line = f"[{ts}] {msg}"
    print(line)
    if CONFIG["log_events"]:
        with open(CONFIG["log_file"], "a", encoding="utf-8") as f:
            f.write(line + "\n")


def capture_frame(sct, monitor):
    """Capture a region of the screen as a numpy array."""
    region = CONFIG["watch_region"]
    if region:
        l, t, w, h = region
        cap_region = {"left": monitor["left"] + l, "top": monitor["top"] + t,
                      "width": w, "height": h}
    else:
        cap_region = monitor

    img = sct.grab(cap_region)
    # Convert to numpy grayscale for fast comparison
    frame = np.array(img)[:, :, :3]  # drop alpha
    gray = np.mean(frame, axis=2).astype(np.uint8)
    return gray


def frame_diff(f1, f2):
    """Mean absolute pixel difference between two grayscale frames."""
    return np.mean(np.abs(f1.astype(int) - f2.astype(int)))


class OBSController:
    def __init__(self):
        self.client = None
        self.paused = False
        self._connect()

    def _connect(self):
        if not OBS_AVAILABLE:
            return
        try:
            self.client = obs.ReqClient(
                host=CONFIG["obs_host"],
                port=CONFIG["obs_port"],
                password=CONFIG["obs_password"],
                timeout=5,
            )
            log("✅ Connected to OBS WebSocket")
        except Exception as e:
            log(f"❌ Could not connect to OBS: {e}")
            self.client = None

    def pause_recording(self):
        if self.paused:
            return
        if self.client:
            try:
                self.client.pause_record()
                self.paused = True
                log("⏸  OBS Recording PAUSED (buffering detected)")
            except Exception as e:
                log(f"[ERROR] Pause failed: {e}")
        else:
            log("⏸  [DEMO] Would pause OBS recording now")
            self.paused = True

    def resume_recording(self):
        if not self.paused:
            return
        if self.client:
            try:
                self.client.resume_record()
                self.paused = False
                log("▶️  OBS Recording RESUMED (stream is live)")
            except Exception as e:
                log(f"[ERROR] Resume failed: {e}")
        else:
            log("▶️  [DEMO] Would resume OBS recording now")
            self.paused = False

    def is_recording(self):
        if self.client:
            try:
                status = self.client.get_record_status()
                return status.output_active
            except:
                return None
        return None


def main():
    log("=" * 60)
    log("OBS Auto-Pause Buffer Detector — Starting")
    log(f"Monitor: {CONFIG['monitor_index']}  |  Check every {CONFIG['sample_interval']}s")
    log(f"Freeze threshold: {CONFIG['freeze_threshold_seconds']}s  |  Resume wait: {CONFIG['resume_wait_seconds']}s")
    log("=" * 60)

    controller = OBSController()

    # Check if OBS is recording
    rec_status = controller.is_recording()
    if rec_status is False:
        log("⚠️  OBS is not currently recording. Start recording in OBS first.")
    elif rec_status is True:
        log("✅ OBS is recording. Monitoring for buffering...")
    else:
        log("⚠️  Could not check OBS status — running in monitor-only mode")

    with mss.mss() as sct:
        monitors = sct.monitors  # index 0 = all monitors combined
        # mss monitor index: 1-based for individual monitors
        mon_idx = CONFIG["monitor_index"]
        if mon_idx >= len(monitors):
            log(f"[WARN] Monitor {mon_idx} not found. Using monitor 1.")
            mon_idx = 1
        monitor = monitors[mon_idx]

        log(f"Watching monitor {mon_idx}: {monitor['width']}x{monitor['height']} "
            f"at ({monitor['left']}, {monitor['top']})")

        prev_frame = capture_frame(sct, monitor)
        freeze_start = None
        still_frozen_since = None
        consecutive_live_frames = 0
        LIVE_FRAMES_NEEDED = int(CONFIG["resume_wait_seconds"] / CONFIG["sample_interval"])

        try:
            while True:
                time.sleep(CONFIG["sample_interval"])
                curr_frame = capture_frame(sct, monitor)
                diff = frame_diff(prev_frame, curr_frame)

                is_frozen = diff < CONFIG["pixel_diff_threshold"]

                if is_frozen:
                    consecutive_live_frames = 0
                    if freeze_start is None:
                        freeze_start = time.time()
                        log(f"🔴 Screen freeze detected (diff={diff:.1f}). Watching...")
                    else:
                        frozen_for = time.time() - freeze_start
                        if frozen_for >= CONFIG["freeze_threshold_seconds"]:
                            if not controller.paused:
                                controller.pause_recording()
                            # Print status every 5 seconds while frozen
                            if int(frozen_for) % 5 == 0:
                                log(f"   Still frozen for {frozen_for:.0f}s...")
                else:
                    # Frame changed — video is moving
                    if freeze_start is not None:
                        freeze_start = None
                        log(f"🟢 Screen activity detected (diff={diff:.1f})")

                    if controller.paused:
                        consecutive_live_frames += 1
                        remaining = LIVE_FRAMES_NEEDED - consecutive_live_frames
                        if remaining > 0:
                            log(f"   Confirming stream is stable ({consecutive_live_frames}/{LIVE_FRAMES_NEEDED})...")
                        else:
                            controller.resume_recording()
                            consecutive_live_frames = 0

                prev_frame = curr_frame

        except KeyboardInterrupt:
            log("\n🛑 Stopped by user.")
            if controller.paused:
                log("Resuming OBS recording before exit...")
                controller.resume_recording()
            sys.exit(0)


if __name__ == "__main__":
    main()