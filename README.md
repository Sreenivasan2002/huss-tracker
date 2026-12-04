# HUSS tracker

Swipe your hands fast in front of the webcam: it plays a "huss" sound and throws a colored **HUSS** on screen.

## Setup (once)
Needs Python 3.13 and a webcam. In this folder:

```powershell
python -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt
```

## Start
Double-click **Start HUSS.bat** (or run `.venv\Scripts\python.exe huss.py` in this folder).

Stand back a bit so your hands and shoulders are in view. Good light makes it faster and more accurate.

## Keys
| Key | What it does |
|---|---|
| Q / Esc | quit |
| F | fullscreen on/off |
| M | mute |
| + / - | harder / easier to trigger (shown bottom right) |

## Tweaks (top of `huss.py`)
- `TRIGGER_SPEED`: how fast you must move, in shoulder-widths per second (default 2.5)
- `COOLDOWN`: minimum time between two HUSS from the same hand
- `CAMERA_INDEX`: change to 1 if the wrong camera opens
- `POP_COLORS`: colors of the HUSS text

## Sounds
`sounds/huss1.wav`, `huss2.wav`, `huss3.wav` are cut from the reference video; one is picked at random each time.
Drop in your own `huss*.wav` files to change the sound.

## Files
- `huss.py`: the app
- `models/`: MediaPipe hand + pose models ([from Google](https://ai.google.dev/edge/mediapipe/solutions/vision/hand_landmarker), Apache 2.0)
- `sounds/fast/`: the original, shorter cuts of the sound
- `.venv/`: the Python environment (not in git; created by the setup step)
