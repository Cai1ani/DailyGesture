# Gesture Music Control

Fist = play/pause. Swipe left/right = prev/next track. Uses your webcam +
MediaPipe hand tracking, and simulates OS media keys so it works with
whatever's playing (Spotify, Apple Music, browser tab, etc).

## Setup

```bash
pip install -r requirements.txt
python3 gesture_music.py
```

Press `q` with the camera window focused to quit.

## Platform notes on media keys (the part most likely to need tweaking)

`pyautogui.press("playpause")` maps to OS-level virtual media keys:

- **macOS**: works out of the box in most cases. First run may prompt for
  Accessibility + Camera permissions in System Settings > Privacy & Security —
  grant both to your terminal app.
- **Windows**: works out of the box.
- **Linux**: `pyautogui` relies on `xdotool` under the hood (X11 only —
  Wayland is unreliable for synthetic key events in general). Install it:
  ```bash
  sudo apt install xdotool
  ```
  If you're on Wayland and it doesn't work, an alternative is swapping the
  `send_*` functions in the script to call `playerctl` instead (works great
  on Linux, controls whatever's the active MPRIS media player):
  ```bash
  sudo apt install playerctl
  ```
  then replace e.g. `pyautogui.press("playpause")` with
  `subprocess.run(["playerctl", "play-pause"])`.

## macOS permissions checklist

This project can need **up to four separate** macOS permissions, granted to
whichever app runs your terminal (VS Code, Terminal.app, etc.) — they live in
different sections of System Settings and none of them imply each other:

- **Camera** — System Settings > Privacy & Security > Camera
- **Accessibility** — System Settings > Privacy & Security > Accessibility
  (only needed if you're using pyautogui-based key simulation instead of the
  AppleScript media control this project actually uses; harmless either way)
- **Automation** — System Settings > Privacy & Security > Automation
  (needed for AppleScript to control Spotify/Music; macOS prompts for this
  automatically on first `osascript` call, but if you accidentally denied it,
  fix it here)
- **Screen & System Audio Recording** — System Settings > Privacy & Security
  > Screen & System Audio Recording (needed for the `screencapture`-based
  screenshot gesture; without it, `screencapture` can silently produce a
  blank/black image and skip the floating thumbnail preview, with no error)

If you grant any of these mid-session, fully quit and reopen the app (not
just the window) for it to take effect.

## If macOS opens the wrong camera (e.g. your iPhone)

macOS's Continuity Camera can register your iPhone as camera index 0 instead
of your Mac's built-in webcam. Run:

```bash
python3 gesture_music.py --list-cameras
```

to see which index actually gives you the built-in camera, then update
`CAM_INDEX` at the top of `gesture_music.py` accordingly. Or just turn off
Continuity Camera on the iPhone (Settings > General > AirPlay & Handoff).


All the knobs are at the top of `gesture_music.py`:

- `GESTURE_COOLDOWN_SEC` — raise this if fist/palm triggers too often.
- `SWIPE_MIN_DISPLACEMENT` — lower this if swipes aren't registering,
  raise it if accidental hand movement triggers swipes.
- `SWIPE_MAX_WINDOW_SEC` — how fast the swipe must happen to count.
- `MIN_DETECTION_CONFIDENCE` / `MIN_TRACKING_CONFIDENCE` — lower if
  MediaPipe struggles to find your hand in poor lighting.

## How it works

1. OpenCV grabs webcam frames.
2. MediaPipe's **Tasks API** (`HandLandmarker`) gives 21 hand landmarks per
   frame. Note: this uses the modern Tasks API, not the older
   `mp.solutions.hands` API you'll see in a lot of older tutorials — that
   legacy API is deprecated and is broken on Apple Silicon Macs (mediapipe
   >= 0.10.10) with no fix planned by Google. First run auto-downloads a
   small (~10MB) hand-landmark model file.
3. Fist/palm classified by comparing each fingertip's position to its
   knuckle joint (extended vs curled) — geometric rule, no ML training needed.
4. Swipe detected by tracking wrist x-position over a short rolling window
   and checking for fast, large horizontal displacement.
5. Actions map to `pyautogui` media key presses.

## Ideas to extend

- Add more gestures (peace sign = volume up, etc.) — the `fingers_extended()`
  dict already gives you a clean feature vector per frame, so you could swap
  the rule-based `classify_pose()` for a tiny KNN/MLP trained on a few hundred
  labeled frames if you want more gesture classes.
- Two-hand gestures (e.g. pinch-zoom style for volume).
- On-screen gesture cooldown indicator (visual "ready" vs "cooling down" cue).