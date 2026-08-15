# Gesture Music Control

Control Spotify with hand gestures via your webcam.

| Gesture | Action |
|---|---|
| Two fingers (index+middle) pointing up | Play / Pause |
| Two fingers pointing right | Next track |
| Two fingers pointing left | Previous track |
| Shaka (thumb + pinky), held for 1.5s | Screenshot |

## Setup

```bash
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
python3 gesture.py
```

First run downloads a small hand-landmark model file (~10MB) automatically.

**Quit:** press `q` with the camera window focused.

## macOS permissions

Grant these to whichever app runs your terminal (VS Code, Terminal.app):

- **Camera** — System Settings > Privacy & Security > Camera
- **Automation** — needed for AppleScript to control Spotify; macOS prompts
  for this automatically on first run
- **Screen & System Audio Recording** — needed for the screenshot gesture

Quit and reopen the app after granting any permission mid-session.

## Useful flags

```bash
python3 gesture.py --debug          # shows per-finger state + detected pose on screen
python3 gesture.py --list-cameras   # lists available camera indexes
```

## Config (top of gesture.py)

| Setting | What it does |
|---|---|
| `CAM_INDEX` | Which camera to use. If macOS opens your iPhone (Continuity Camera) instead of your webcam, run `--list-cameras` and change this. |
| `MEDIA_APP` | `"Spotify"` or `"Music"` (Apple Music) |
| `GESTURE_COOLDOWN_SEC` | Min time between instant gestures firing again |
| `SCREENSHOT_HOLD_SEC` | How long shaka must be held before it triggers |

## Known limitations

- `mediapipe` is pinned to `0.10.30` in `requirements.txt` — newer versions
  crash on Apple Silicon Macs (unresolved upstream GPU/Metal bug). Don't
  remove the version pin.
- Screenshots save via `screencapture` without the native floating thumbnail
  preview (that requires routing through the real OS shortcut, which proved
  unreliable to simulate).