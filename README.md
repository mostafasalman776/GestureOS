# GestureOS

Control your Windows computer with your hands through a webcam. The right hand drives the mouse and the left hand sets the volume. It was built as a Computer Vision course project.

![Gestures](docs/gestures.png)

## How it works

1. OpenCV reads the webcam at 640×480, 30 fps.
2. MediaPipe Hand Landmarker finds up to two hands and their 21 landmarks each.
3. Each hand's pose is classified from its normalized landmarks (wrist at the origin, scaled by palm size). A rule-based classifier works out of the box. A model trained on your own recordings (SVM, random forest or kNN) can replace it.
4. A small state machine per hand turns poses into actions. It handles clicks, drag, scroll, volume and mute, and protects against accidental commands: a pose must hold a few frames, a pinch has to start from a raised index, the pinch releases with hysteresis, and there is a short cooldown after every command.
5. The cursor is smoothed with a 1€ filter and moves with speed-based acceleration.

## Gestures

| Hand | Gesture | Action |
|---|---|---|
| Right | Any pose except open palm | Move the cursor |
| Right | Raise the index, then pinch thumb and index and let go | Left click (twice within 1 s is a double click) |
| Right | Pinch and hold 0.8 s, then move | Drag |
| Right | Thumb touches middle finger | Right click |
| Right | Two fingers up, tilt them up or down | Scroll, keeps going until you change pose |
| Right | Open palm | Pause control |
| Left | L shape, open or close thumb and index | Volume |
| Left | Fist for 1 s | Mute or unmute |
| Left | Thumbs up | Play or pause the last media (browser, Spotify) |
| Left | Thumb pointing right / left | Skip the video forward / back (arrow keys, repeats every 0.5 s while held) |
| Right | Pinky up alone, draw a letter, fold the pinky | B Brave, S Spotify, O File Explorer, N Notepad, W close window, M minimize window |

Keyboard: `Space` pauses control, `L` shows or hides the landmarks, `H` swaps the hands.

## Run it

Windows 10 or 11, Python 3.12 and a webcam.

```powershell
python -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt
.venv\Scripts\python.exe app.py
```

The hand model (`models/hand_landmarker.task`, about 7.5 MB) downloads on the first run.

## Train your own pose model

1. **Collect data:** pick a pose and a hand, then record about 300 samples. Each person records under their own participant name.
2. **Train and evaluate:** compares the rules baseline with SVM, random forest and kNN using leave-one-person-out, macro F1 and a confusion matrix. Pick a model and press Use.

Recordings stay in `data/` and trained models in `models/`. Git ignores both folders.

## Tests

```powershell
.venv\Scripts\python.exe -m pytest -q
```

## Project layout

- `app.py`: entry point
- `gestureos/tracker.py`: MediaPipe hand tracking and steady left/right labels
- `gestureos/features.py`, `poses.py`, `model.py`: features, rules classifier and trained models
- `gestureos/gestures.py`: the gesture state machines
- `gestureos/controller.py`: mouse and volume output
- `gestureos/worker.py`: camera loop on a background thread
- `gestureos/ui/`: the PySide6 interface
- `docs/SPEC.md`: the full design contract
