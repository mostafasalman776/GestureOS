# GestureOS build spec

Desktop app (Python 3.12, Windows) that controls the mouse with the right hand and system volume with the left hand through the webcam. Course: Computer Vision. Deadline 2026-12-14.

Design: claude.ai canvas page "B · Graphite" (https://claude.ai/artifact/Ns5SPQCRknQMGMzjaMGdvR). Look: background #141415, sidebar #0f0f10, card #19191b, raised #232325, hairline rgba(237,237,237,0.08), text #ededed / #a1a1a6 / #85858b, primary button #ededed with dark text, font Geist (fallback Segoe UI) and Geist Mono (fallback Consolas). Color only in the hand skeleton, one color per finger: thumb #f5b84a, index #5fc7f0, middle #a78bfa, ring #6ee7a8, pinky #f472b6, palm #5f5e5a. Error #e5484d, positive #4cc38a, highlight #f5b84a.

## Layout

```
app.py                      entry: python app.py
gestureos/
  settings.py               Settings dataclass + load/save settings.json       (core)
  features.py               landmark normalization and feature vector          (core)
  poses.py                  POSES list + rules-only baseline classifier        (core)
  gestures.py               Action types, Debouncer, MouseFSM, VolumeFSM       (core)
  dataset.py                CSV samples append / load / counts                 (core)
  model.py                  train + compare + save/load pose classifier        (core)
  tracker.py                MediaPipe wrapper                                  (runtime)
  controller.py             pyautogui + pycaw, applies Actions                 (runtime)
  worker.py                 QThread camera loop                                (runtime)
  ui/                       PySide6 window, pages, theme                       (runtime)
  ui/setup.py               first-run wizard (data/setup_done marks it done)   (runtime)
tests/                      pytest, core only (no camera, no OS calls)
data/landmarks.csv          collected samples
models/pose_model.joblib    trained model in use
```

## Contracts

Landmarks: `np.ndarray` shape (21, 3), float, MediaPipe normalized image coords (x, y in 0..1, z relative), from the frame AFTER horizontal flip (mirror). Hand label "Right" / "Left" means the user's real hand.

### settings.py
```python
@dataclass
class Settings:
    camera_index: int = 0
    mouse_hand: str = "Right"          # other hand = volume
    mirror: bool = True
    show_landmarks: bool = True
    detection_confidence: float = 0.7
    stable_frames: int = 2
    command_frames: int = 4            # frames to confirm pinch_index, pinch_middle, two_fingers
    smoothing: float = 0.35            # cursor steadiness (1 euro filter); higher = steadier and slower
    pinch_distance: float = 0.30       # tip distance / palm size that counts as touching (rules)
    pinch_release: float = 0.40        # tip distance / palm size above which a held pinch ends
    command_hold: float = 0.15         # s a pose must be held before right click / scroll
    command_cooldown: float = 0.35     # s without new discrete commands after a click or drag end
    arm_window: float = 0.5            # s a pinch may start after an index-up pose (point, volume, two_fingers)
    pointer_speed: float = 1.0         # cursor gain, doubled while the stable pose is point
    drag_after: float = 0.8            # s (0.4 turned normal 0.5-0.7 s click pinches into drags)
    double_click_window: float = 1.0   # s between two pinch clicks that make a double click
    mouse_area: tuple = (0.45, 0.25, 0.85, 0.65)   # x0, y0, x1, y1 in frame coords
    volume_closed: float = 0.15
    volume_open: float = 1.10
    mute_hold: float = 1.0             # s
def load(path="settings.json") -> Settings
def save(s: Settings, path="settings.json") -> None
```

### features.py
- `palm_size(lm) -> float`: 2D distance landmark 0 to 9.
- `tip_distance(lm, a, b) -> float`: 2D distance between landmarks a and b divided by palm_size.
- `normalize(lm) -> np.ndarray (21,3)`: subtract wrist (0), divide by palm_size.
- `extract(lm) -> np.ndarray` of length `FEATURE_LEN`: flattened normalize(lm) (63) + 5 finger bend angles in radians (angle at PIP for fingers, at IP for thumb) + 4 tip distances thumb tip (4) to tips 8, 12, 16, 20. Invariant to translation and scale.

### poses.py
`POSES = ["point", "pinch_index", "pinch_middle", "two_fingers", "open_palm", "fist", "volume", "none"]`
`rules_classify(lm, settings) -> tuple[str, float]`: finger up/down from angles + pinch from tip_distance < settings.pinch_distance. "volume" = thumb and index extended, other three folded, thumb and index not touching. Confidence 1.0 for a clear match, else ("none", 0.0).

### gestures.py
Actions (frozen dataclasses): `Move(x, y)` (0..1 screen fraction), `LeftClick()`, `DoubleClick()`, `RightClick()`, `DragStart()`, `DragEnd()`, `Scroll(clicks: int)` (+ up), `SetVolume(level: float 0..1)`, `ToggleMute()`, `PlayPause()`, `Paused(on: bool)`.

`Debouncer(n, n_command=None)`: `.update(pose) -> str | None` returns the pose only after it was seen n frames in a row (n_command for pinch_index, pinch_middle, two_fingers; default n), else the last stable pose (None at start).

`MouseFSM(settings)`: `.update(pose: str | None, lm | None, t: float) -> list[Action]`. `pose` is already debounced; `lm None` = hand lost.
- Cursor anchor is landmark 5 (index MCP), not the tip, so the cursor does not jump when fingers fold. Map anchor through `mouse_area` to 0..1 (not clamped, so the relative pointer keeps moving when the hand leaves the area), smooth x and y with a 1 euro filter on the frame timestamps (min_cutoff = 0.5 + (1 - smoothing) * 2.5 Hz, beta 0.5 (0..1 coords, so larger than the pixel-space 0.02), d_cutoff 1.0; restarted on resume from pause).
- Pointer acceleration: only the very first frame of a run places the cursor at the absolute mapping. When the hand comes back (after leaving the frame, a pause or a freeze) the cursor stays where it is: the worker sets MouseFSM.where to the real OS cursor (OSController.cursor), so the hand can be re-centred like lifting a mouse, and a touchpad move in between is respected. After that cursor += gain * delta, delta = change of the filtered position in mouse_area units, speed = |delta| / dt, gain = pointer_speed * clamp(speed / 0.5, 0.6, 3.0), times 2 while the stable pose is point (index up = travel fast, a closed hand = aim at normal speed). |delta| < 0.002 per frame is tremor and does not move it. Cursor clamped to 0..1. When the cursor freezes for a pinch or a right click it first goes back to where the thumb started closing: walking back over the last 0.3 s while the thumb-to-index (or thumb-to-middle) distance was strictly larger, frame after frame. Moving the thumb in drags the hand and the cursor with it, but motion made before the thumb moved is the user's aim and stays. Replaying the 2026-12-12 free session, the pull-back per pinch fell from a median of about 23 px to 6 px. Scroll does not undo. After a frozen period it keeps its place and only the deltas restart, so a drag does not jump. There is no snap to the screen edge (the user re-centres the hand instead). gestures.frame_edge(lm) names the camera frame edge a landmark is within 0.03 of; the worker puts it in the status as mouse.edge and the window shows a toast once per edge, "Hand near the left edge of the camera", while control is on.
- Any pose except open_palm moves the cursor (user asked for free finger shape, 2026-12-11). Open palm on the mouse hand pauses both hands: while paused the worker feeds the volume FSM no pose. two_fingers with the thumb out (poses.thumb_out) is treated as point: a relaxed move pose; scroll needs the thumb tucked.
- pinch_index: the pose label starts the pinch only if, within the last arm_window s, an index-up pose (point, volume, two_fingers) was the label or the shape itself showed the index straight (bend > 2.3 rad) and apart from the thumb (tip_distance(4, 8) > pinch_release); the shape path exists because a model can keep labelling the open hand pinch_index between pinches, so a fist drifting into a pinch never clicks, and not during cooldown. A pinch start within 1.0 s after a RightClick is ignored (no click, no drag). While pinching, the cursor is frozen (Heisenberg effect, Wolf et al. CHI 2020) until DragStart or release; moves resume while dragging. Held >= drag_after -> DragStart once. The pinch ends only when tip_distance(4, 8) > pinch_release (hysteresis, whatever pose label arrives) or on open_palm or hand lost: dragging -> DragEnd, else LeftClick. A second pinch click within double_click_window of the first, with the cursor within 0.03 of the first click, emits Move(first click spot) + DoubleClick() instead of LeftClick, because two pinches cannot fit inside the OS double-click time.
- pinch_middle: cursor frozen; RightClick once per entry after the pose is held command_hold.
- two_fingers: cursor holds still. After command_hold, the index and middle fingertip height at that moment is the start point; the offset from it past a 0.015 dead zone sets a scroll speed (250 clicks/s per frame height) that keeps going until the pose changes, up = positive.
- Cooldown: after LeftClick, RightClick or DragEnd, no RightClick, pinch start or scroll click for command_cooldown. Move is not affected.
- open_palm: Paused(True) once, no moves until any other pose arrives, then Paused(False).
- hand lost or none: no actions; an active drag ends with DragEnd.

`VolumeFSM(settings)`: `.update(pose, lm, t) -> list[Action]`.
- volume pose: level = (tip_distance(4,8) - volume_closed) / (volume_open - volume_closed), clamped 0..1, EMA smoothed, sent in 5 % steps, only once the smoothed level is 0.0375 away from the last sent step (hysteresis, so a held hand keeps one level). When the pose ends, the level sent 0.3 s before the last volume frame is restored, because closing the fingers to stop lowers it first.
- any other pose: level locked, nothing emitted.
- fist held >= mute_hold: ToggleMute once per hold.
- thumbs up (four fingers folded, thumb away from the palm and above every other landmark), checked by shape on any label since the classifier has no such class, held 0.3 s: PlayPause once per hold. It never counts as a fist, so it does not mute.
- controller sends PlayPause as the media play/pause key, which Windows routes to the last media session.

### dataset.py
CSV columns: `participant, hand, pose, f0 .. f{FEATURE_LEN-1}`.
`append(path, participant, hand, pose, rows: list[np.ndarray])`, `load(path) -> (X, y, groups)`, `counts(path) -> dict pose -> (samples, participants)`.

### model.py
`compare(X, y, groups) -> dict[name, Result]` for "SVM (RBF)", "Random forest", "k-NN, k = 5": leave-one-person-out when groups has >= 2 people, else stratified 5-fold. Result: accuracy, macro_f1, predict_ms (one sample), confusion (row-normalized %, POSES order), fitted estimator (fit on all data). Small grid search for SVM C/gamma and RF n_estimators inside training folds is welcome but optional.
Also "Rules only" baseline on the same data: the first 63 features are normalize(lm), and rules only use angles and distance ratios, so `rules_classify(X[i, :63].reshape(21, 3), settings)` works on stored rows. No fitted estimator for it.
`save(estimator, path)`, `load(path) -> PoseModel | None`. `PoseModel.predict(lm) -> (pose, prob)` uses `extract`. The worker uses the model's label as is, with no fallback to the rules: on a labelled real-hand recording the fallback read a relaxed hand as open palm (88%, an unwanted pause) and dropped the left fist from 98% to 68%. The rules run only when no model is saved.

### Runtime
- tracker.py: `HandTracker(settings).process(bgr) -> list[Hand(label, lm, score)]`. Use `mediapipe.solutions.hands` if present, else Tasks `HandLandmarker` with `models/hand_landmarker.task` (download from the official https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/latest/hand_landmarker.task if missing). Verify the handedness label matches the real hand on a mirrored frame and swap if not.
- controller.py: `OSController.apply(action)`. Screen size from pyautogui. `pyautogui.PAUSE = 0`. Volume and mute through pycaw `IAudioEndpointVolume` (`SetMasterVolumeLevelScalar`, `GetMute/SetMute`).
- worker.py: QThread. Capture, flip if mirror, track, route hands (mouse_hand -> MouseFSM, other -> VolumeFSM), classify (PoseModel if models/pose_model.joblib exists else rules), debounce, apply actions only when control is on and not collecting. Signals: frame (QImage with skeleton drawn in finger colors), status dict (fps, latency ms, per-hand pose + conf, last action, volume level, paused), samples recorded. Collect mode: append extract(lm) of the chosen hand with the chosen pose until N samples.
- ui: sidebar (Live, Collect data, Train and evaluate, Settings, shortcut keycaps), pages as in the design, empty/error states (no camera, no hand, paused, no data). Shortcuts: Space pause, L landmarks, H swap hands.

## First-run setup

When data/setup_done is missing the window opens SetupPage instead of the sidebar app, with control off. It walks ui.setup.STEPS (every pose, right hand, plus volume and fist on the left), each with the ui.pose_art drawing: a 3 s count, then worker.collect_start(pose, hand, 150, 'user-<date-time>'). 'Redo this pose' calls worker.collect_cancel, which drops the run. After the last pose it runs TrainJob on all of data/landmarks.csv, starts with the model with the best macro F1 in use and shows a Use button per model (Rules only removes the model file), writes data/setup_done and turns control on when the user presses Start. Collect data has a Redo setup button.{nl}
TrainJob saves every Result of a training to models/results.joblib. The Train page loads it when it opens, so any model, or the rules, can be put in use later without training again (ui.train.use_model).

Models compared: SVM (RBF), random forest, k-NN (k = 5), a small neural net (MLP, 64 hidden units, about 1 ms per prediction against about 14 ms for the forest) and the rules.

## Letters drawn with the pinky

- Open palm pauses only when all four fingers are also straight by shape (bend > 2.3 rad); otherwise the label counts as none. The model gave open palm for 2-3 frames while the pinky rose out of a fist, which paused the start of letters.
- Mouse hand, checked by shape on any label (the classifier has no class for it): only the pinky straight (bend > 2.3 rad, index, middle and ring below). 3 frames up start a stroke. While drawing only the pinky counts (the ring finger lifts with it for a few frames mid-letter), and the stroke ends once the pinky has stayed folded 0.3 s. While drawing the cursor holds and clicks are off; the stroke is the pinky tip (landmark 20) in frame coords and is drawn on the camera view in the pinky colour. Not while pinching or paused; losing the hand drops the stroke.
- A stroke shorter than 0.08 frame widths is a twitch and does nothing. Otherwise `letters.recognize` matches it: $1 recognizer (Wobbrock et al., UIST 2007) without the rotation step, since M/W and N/Z differ only by rotation. 64 resampled points, scaled to a unit box (uniform when the stroke is a line), centred, mean point distance to one-stroke templates; score = 1 - d / (0.5 * sqrt 2), accepted at >= 0.7. O has a clockwise and an anticlockwise template. B has three: stem first (up from the bottom), bumps first from the top and then up the stem, and that path backwards, since a real hand drew B in both later orders and the matcher follows stroke order.
- Actions (`Letter(ch)`, ch None when no match): B Brave, S Spotify (spotify: URI), O File Explorer, N Notepad, all through ShellExecute (`os.startfile`); W sends WM_CLOSE and M minimizes the foreground window, never GestureOS's own. A toast names the action, or says "Letter not clear, draw it bigger".

- Staying paused: while paused, the open_palm label counts even without four straight fingers, and resuming needs any other pose held 0.3 s (trace 2026-12-13: a flicker of point ended the pause 8 times in 6 s).
- Camera: `fast_camera` (default off: the driver kept the fixed exposure after the app closed and the image stayed black) fixes the exposure at -6 (about 1/64 s). With auto exposure the webcam dropped to 15 fps in dim light; fixed it gives 30 fps, with a darker image. Off asks the driver for auto exposure again.
- Lost hand: when MediaPipe loses a hand that is still in view (blur in a dark room), the tracker moves the hand's last landmarks by the median optical flow inside its box for up to 1 s, so the cursor keeps following. The shape stays the last one read, so no new command fires. `detection_confidence` default is 0.5 and MediaPipe presence/tracking 0.5.
- Letters: any drawing reads as its closest letter (MIN_SCORE 0). Only a straight stroke (no point farther than 15% of its length from the end-to-end line) acts on nothing.
- Speeds flipped (user, 2026-12-13): a closed hand moves the cursor at 2x (`_FIST_BOOST`) to travel; index up stays at normal speed to aim and click.
- Click undo never pulls back along the way the hand travelled before the thumb moved (that was the aim; clicks landed short). Replaying two traces, the median pull-back along the approach went from about 25 px to 0.
- Face filter: a hand on a face box is kept only if it was seen off every face within 0.6 s (a hand passing in front of the face). A face read as a hand is never off the face, so it stays dropped. Faces are looked for at once when a new hand appears. `detection_confidence` is back at 0.7: at 0.5 the face was read as a hand in a lit room.
- A hand that leaves the frame is not followed: no optical-flow following when the hand was last seen within 0.04 of the frame border, and following stops on the first frame where nothing moves where the hand was (a still hand is not blurred, so MediaPipe would see it).
- Volume changes only while the left hand shows index up with middle, ring and pinky folded, whatever the model says: it labelled open and closed hands "volume". Replaying the last logs cuts volume changes by about a third.
- A pinch also starts when the model says "none" but the thumb touches a mostly open index (tip_distance(4, 8) <= pinch_distance, index bend > 2.0 rad); a closing fist reads "none" with the thumb on a curled index (bend < 1.6 in 75 % of fist frames) and does not click. Replaying the last two logs, clicks go from 7-8 to 19-24.
- Video skip (left hand): four fingers folded, thumb straight, mostly horizontal and its tip the outermost point of the hand (`poses.thumb_side`). Held 0.3 s -> SeekForward (thumb to the user's right) or SeekBack, then again every 0.5 s while held. The controller presses the Right / Left arrow, which goes to the front window. It never mutes, though the model reads it as a fist. Replaying four old logs (no skips meant) gave 3 accidental skips.
- A 240x180 mini camera floats on top while the main window is minimized or behind another app. It shows the landmarks and a status line, takes no focus, can be dragged (place saved as `mini_pos`), and × hides it until the main window is used again.
- The video skip counts the four fingers as folded when each fingertip is nearer the wrist than its knuckle, so a fist turned thumb-outward (fingers seen edge-on, drawn straight by MediaPipe) still skips back. The thumb only has to be more horizontal than vertical.
- Fast camera is on by default again; the camera is put back on auto exposure whenever the app releases it, so other apps no longer get a black image.
- The camera view keeps the camera's 4:3 shape (it used to crop to 16:9), fits the space, and the side cards end where the picture ends. Sidebar shortcut keys share one width so their labels line up.
