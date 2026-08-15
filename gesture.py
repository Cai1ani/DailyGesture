"""
Gesture-controlled music player.

Fist (all fingers curled)          -> Pause
Open palm (all fingers out)        -> Play
Two fingers (index+middle) right   -> Next track
Two fingers (index+middle) left    -> Previous track

Uses MediaPipe's Tasks API (HandLandmarker) for hand tracking -- NOT the old
mp.solutions.hands API, which Google has deprecated and which is broken on
Apple Silicon Macs as of mediapipe >= 0.10.10 with no fix planned.

Controls playback via AppleScript, directly targeting Spotify (or Apple
Music -- see MEDIA_APP below). NOT via pyautogui media-key simulation:
macOS's pyautogui keyboard mapping has no entry for
playpause/nexttrack/prevtrack, so those calls silently no-op on Mac --
AppleScript is what actually works reliably here.

Setup:
    pip install -r requirements.txt
    python3 gesture_music.py
    (first run downloads a small hand-landmark model file automatically)

Quit:
    press 'q' with the camera window focused
"""

import os
import sys
import time
import urllib.request
import subprocess

import cv2
import mediapipe as mp
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision

# ----------------------------------------------------------------------
# Config
# ----------------------------------------------------------------------
CAM_INDEX = 0  # If macOS opens your iPhone (Continuity Camera) instead of the
               # built-in webcam, try CAM_INDEX = 1, 2, etc. -- run with
               # `python3 gesture_music.py --list-cameras` to see what's available.
GESTURE_COOLDOWN_SEC = 3.0     # min time between gesture-triggered actions
SCREENSHOT_HOLD_SEC = 1.5      # shaka 手勢要連續保持幾秒才觸發
MIN_HAND_DETECTION_CONFIDENCE = 0.6
MIN_HAND_PRESENCE_CONFIDENCE = 0.6
MIN_TRACKING_CONFIDENCE = 0.5

MODEL_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "hand_landmarker.task")
MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/hand_landmarker/"
    "hand_landmarker/float16/latest/hand_landmarker.task"
)

# Which app to control via AppleScript. Change to "Music" if you use Apple
# Music instead of Spotify. Both support the same playpause / next track /
# previous track verbs.
MEDIA_APP = "Spotify"

# Landmark indices (MediaPipe Hands, 21 points -- same indexing as before)
WRIST = 0
FINGER_TIPS = {"thumb": 4, "index": 8, "middle": 12, "ring": 16, "pinky": 20}
FINGER_PIPS = {"thumb": 3, "index": 6, "middle": 10, "ring": 14, "pinky": 18}

# Standard 21-point hand skeleton connections, for manual drawing
# (the old mp.solutions.drawing_utils helper isn't available in this API path)
HAND_CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 4),          # thumb
    (0, 5), (5, 6), (6, 7), (7, 8),          # index
    (5, 9), (9, 10), (10, 11), (11, 12),     # middle
    (9, 13), (13, 14), (14, 15), (15, 16),   # ring
    (13, 17), (17, 18), (18, 19), (19, 20),  # pinky
    (0, 17),                                 # palm base
]


def ensure_model_downloaded():
    if os.path.exists(MODEL_PATH):
        return
    print(f"Downloading hand landmark model to {MODEL_PATH} (one-time, ~10MB)...")
    urllib.request.urlretrieve(MODEL_URL, MODEL_PATH)
    print("Done.")


def fingers_extended(landmarks, handedness_label):
    """
    Returns dict finger_name -> bool (extended or not), using a simple
    'tip further from wrist than pip joint' geometric rule.
    Thumb is handled separately since it moves sideways, not up/down.
    `landmarks` is a list of NormalizedLandmark (has .x, .y, .z).
    """
    result = {}

    for name in ["index", "middle", "ring", "pinky"]:
        tip = landmarks[FINGER_TIPS[name]]
        pip = landmarks[FINGER_PIPS[name]]
        result[name] = tip.y < pip.y

    thumb_tip = landmarks[FINGER_TIPS["thumb"]]
    thumb_ip = landmarks[3]
    if handedness_label == "Right":
        result["thumb"] = thumb_tip.x < thumb_ip.x
    else:
        result["thumb"] = thumb_tip.x > thumb_ip.x

    return result


def classify_pose(finger_state, landmarks):
    non_thumb = ["index", "middle", "ring", "pinky"]
    extended_non_thumb = [f for f in non_thumb if finger_state[f]]

    if len(extended_non_thumb) == 0 and not finger_state["thumb"]:
        return "fist"
    if len(extended_non_thumb) >= 4:
        return "palm"

    # Two fingers (index + middle) extended, pointing left/right
    if set(extended_non_thumb) == {"index", "middle"}:
        index_mcp = landmarks[5]
        index_tip = landmarks[FINGER_TIPS["index"]]
        dx = index_tip.x - index_mcp.x
        dy = index_tip.y - index_mcp.y

        if dy < -0.05 and abs(dy) > abs(dx):
            return "point_up"
        if abs(dx) > 0.05:
            return "point_right" if dx > 0 else "point_left"

    # Shaka (thumb + pinky extended, other three fingers curled)
    if finger_state["thumb"] and extended_non_thumb == ["pinky"]:
        return "shaka"

    return "other"


def draw_landmarks(frame, landmarks):
    h, w = frame.shape[:2]
    pts = [(int(lm.x * w), int(lm.y * h)) for lm in landmarks]
    for a, b in HAND_CONNECTIONS:
        cv2.line(frame, pts[a], pts[b], (0, 200, 0), 2)
    for x, y in pts:
        cv2.circle(frame, (x, y), 4, (0, 100, 255), -1)


def _run_applescript(script):
    """Fire-and-forget AppleScript call. Errors are swallowed on purpose --
    e.g. if the target app isn't running -- so a missed gesture never
    crashes the whole session."""
    try:
        subprocess.run(
            ["osascript", "-e", script],
            check=False,
            capture_output=True,
            timeout=2,
        )
    except Exception as e:
        print(f"AppleScript call failed: {e}")


def send_play():
    _run_applescript(f'tell application "{MEDIA_APP}" to play')

def send_pause():
    _run_applescript(f'tell application "{MEDIA_APP}" to pause')

def send_play_pause_toggle():
    _run_applescript(f'tell application "{MEDIA_APP}" to playpause')


def send_next_track():
    _run_applescript(f'tell application "{MEDIA_APP}" to next track')


def send_prev_track():
    _run_applescript(f'tell application "{MEDIA_APP}" to previous track')


def take_screenshot():
    timestamp = time.strftime("%Y%m%d_%H%M%S")
    path = os.path.expanduser(f"~/Desktop/gesture_screenshot_{timestamp}.png")
    subprocess.run(["screencapture", path], check=False)
    print(f"Screenshot saved: {path}")


def list_available_cameras(max_index=5):
    print("Probing for available cameras (this may print some AVFoundation warnings, that's normal)...")
    for i in range(max_index):
        cap = cv2.VideoCapture(i, cv2.CAP_AVFOUNDATION)
        if cap.isOpened():
            ok, frame = cap.read()
            if ok:
                h, w = frame.shape[:2]
                print(f"  index {i}: OK, frame size {w}x{h}  <-- try CAM_INDEX = {i}")
            else:
                print(f"  index {i}: opened but no frame")
            cap.release()
        else:
            print(f"  index {i}: not available")


def main():
    debug = "--debug" in sys.argv

    if "--list-cameras" in sys.argv:
        list_available_cameras()
        return

    ensure_model_downloaded()

    base_options = mp_python.BaseOptions(
        model_asset_path=MODEL_PATH,
        delegate=mp_python.BaseOptions.Delegate.CPU,
    )
    options = vision.HandLandmarkerOptions(
        base_options=base_options,
        running_mode=vision.RunningMode.IMAGE,
        num_hands=1,
        min_hand_detection_confidence=MIN_HAND_DETECTION_CONFIDENCE,
        min_hand_presence_confidence=MIN_HAND_PRESENCE_CONFIDENCE,
        min_tracking_confidence=MIN_TRACKING_CONFIDENCE,
    )
    detector = vision.HandLandmarker.create_from_options(options)

    cap = cv2.VideoCapture(CAM_INDEX, cv2.CAP_AVFOUNDATION)
    if not cap.isOpened():
        print("Could not open webcam. Check CAM_INDEX / camera permissions "
              "(macOS: System Settings > Privacy & Security > Camera).")
        return

    # macOS/AVFoundation often reports the camera as "open" before the
    # capture stream has actually started -- the first several read()
    # calls can fail even though nothing is wrong. Give it a moment.
    warm_up_ok = False
    for _ in range(50):
        ok, _ = cap.read()
        if ok:
            warm_up_ok = True
            break
        time.sleep(0.05)

    if not warm_up_ok:
        print("Camera opened but never produced a frame after warm-up. "
              "Try closing other apps using the camera (Zoom, Photo Booth, "
              "another Python process) and rerun.")
        cap.release()
        return

    last_pose_action_time = 0.0
    last_pose = None
    status_text = "Waiting for hand..."

    hold_pose = None
    hold_start_time = 0.0
    hold_triggered = False

    consecutive_failures = 0
    MAX_CONSECUTIVE_FAILURES = 30  # ~1 second at 30fps of dropped frames

    while True:
        ok, frame = cap.read()
        if not ok:
            consecutive_failures += 1
            if consecutive_failures > MAX_CONSECUTIVE_FAILURES:
                print("Lost the camera stream (too many failed reads in a row). Exiting.")
                break
            time.sleep(0.01)
            continue
        consecutive_failures = 0

        frame = cv2.flip(frame, 1)  # mirror for natural interaction
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)

        result = detector.detect(mp_image)

        now = time.time()

        if result.hand_landmarks:
            landmarks = result.hand_landmarks[0]
            handedness_label = result.handedness[0][0].category_name

            draw_landmarks(frame, landmarks)

            # --- Pose classification ---
            finger_state = fingers_extended(landmarks, handedness_label)
            pose = classify_pose(finger_state, landmarks)

            if debug:
                debug_line = "  ".join(
                    f"{name}:{'OPEN' if extended else 'curl'}"
                    for name, extended in finger_state.items()
                )
                cv2.putText(
                    frame, debug_line, (10, 60),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 220, 255), 1
                )
                cv2.putText(
                    frame, f"pose={pose}  hand={handedness_label}", (10, 85),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 220, 255), 1
                )

            if pose != "other" and pose != last_pose:
                if now - last_pose_action_time > GESTURE_COOLDOWN_SEC:
                    if pose == "point_up":
                        send_play_pause_toggle()
                        status_text = "Point up -> Play/Pause"
                    elif pose == "point_right":
                        send_next_track()
                        status_text = "Point right -> Next track"
                    elif pose == "point_left":
                        send_prev_track()
                        status_text = "Point left -> Previous track"
                    last_pose_action_time = now

            if pose == "shaka":
                if hold_pose != "shaka":
                    hold_pose = "shaka"
                    hold_start_time = now
                    hold_triggered = False
                elapsed = now - hold_start_time
                if not hold_triggered and elapsed >= SCREENSHOT_HOLD_SEC:
                    take_screenshot()
                    status_text = "Shaka held -> Screenshot!"
                    hold_triggered = True
                elif not hold_triggered:
                    status_text = f"Hold shaka... {elapsed:.1f}/{SCREENSHOT_HOLD_SEC}s"
            else:
                hold_pose = None
                hold_triggered = False

            last_pose = pose
        else:
            last_pose = None
            hold_pose = None
            hold_triggered = False

        cv2.putText(
            frame, status_text, (10, 30),
            cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2
        )
        cv2.putText(
            frame, "Point up=play/pause  L/R=prev/next  Shaka(hold)=screenshot  q=quit", (10, frame.shape[0] - 15),
            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1
        )

        cv2.imshow("Gesture Music Control", frame)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()
    detector.close()


if __name__ == "__main__":
    main()