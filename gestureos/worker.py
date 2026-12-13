"""Camera loop in a QThread. Never lets an exception kill the thread: errors become the error state."""
import threading
import time
import traceback

import cv2
from PySide6.QtCore import QPointF, Qt, QThread, Signal
from PySide6.QtGui import QColor, QImage, QPainter, QPen

from . import dataset, features, model as pose_model, paths
from .controller import OSController
from .gestures import (SeekBack, SeekForward, COMMAND_POSES, DoubleClick, DragEnd, DragStart, Debouncer, LeftClick, Letter, MouseFSM, Paused, PlayPause, frame_edge, RightClick,
                       SetVolume, ToggleMute, VolumeFSM)
from .letters import ACTIONS as LETTER_ACTIONS
from .poses import rules_classify
import json, os
_LOG = open(os.environ["GESTUREOS_LOG"], "w", buffering=1, encoding="utf-8") if os.environ.get("GESTUREOS_LOG") else None
from .tracker import HandTracker

THUMB, INDEX, MIDDLE, RING, PINKY, PALM = "#f5b84a", "#5fc7f0", "#a78bfa", "#6ee7a8", "#f472b6", "#5f5e5a"
# (color, landmark pairs)
BONES = [
    (PALM, [(0, 1), (0, 5), (5, 9), (9, 13), (13, 17), (0, 17)]),
    (THUMB, [(1, 2), (2, 3), (3, 4)]),
    (INDEX, [(5, 6), (6, 7), (7, 8)]),
    (MIDDLE, [(9, 10), (10, 11), (11, 12)]),
    (RING, [(13, 14), (14, 15), (15, 16)]),
    (PINKY, [(17, 18), (18, 19), (19, 20)]),
]
DOT = {**{i: THUMB for i in (1, 2, 3, 4)}, **{i: INDEX for i in (5, 6, 7, 8)},
       **{i: MIDDLE for i in (9, 10, 11, 12)}, **{i: RING for i in (13, 14, 15, 16)},
       **{i: PINKY for i in (17, 18, 19, 20)}, 0: PALM}
LOGGED = {LeftClick: "Left click", DoubleClick: "Double click", RightClick: "Right click", DragStart: "Drag start",
          DragEnd: "Drag end", ToggleMute: "Mute toggled", PlayPause: "Play / pause", SeekForward: "Forward",
          SeekBack: "Back"}


def to_qimage(bgr, hands, draw: bool, stroke=None) -> QImage:
    h, w = bgr.shape[:2]
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    img = QImage(rgb.data, w, h, 3 * w, QImage.Format_RGB888).copy()
    if draw and hands:
        p = QPainter(img)
        p.setRenderHint(QPainter.Antialiasing)
        for hand in hands:
            pts = [QPointF(x * w, y * h) for x, y, _ in hand.lm]
            for col, pairs in BONES:
                p.setPen(QPen(QColor(col), 3))
                for a, b in pairs:
                    p.drawLine(pts[a], pts[b])
            p.setPen(QPen(QColor("#141415"), 1))
            for i, pt in enumerate(pts):
                p.setBrush(QColor(DOT[i]))
                p.drawEllipse(pt, 4.5, 4.5)
        p.end()
    if stroke and len(stroke) > 1:  # pinky letter being drawn
        p = QPainter(img)
        p.setRenderHint(QPainter.Antialiasing)
        pen = QPen(QColor(PINKY), 6)
        pen.setCapStyle(Qt.RoundCap)
        pen.setJoinStyle(Qt.RoundJoin)
        p.setPen(pen)
        p.drawPolyline([QPointF(x * w, y * h) for x, y in stroke])
        p.end()
    return img


class _Role:
    """Per-hand state: debouncer and how many frames the raw pose has held."""
    def __init__(self, s, fsm):
        self.fsm, self.deb, self.last, self.streak, self.n = fsm, Debouncer(s.stable_frames, s.command_frames), None, 0, s.stable_frames

    def reset(self, s):
        self.deb, self.last, self.streak = Debouncer(s.stable_frames, s.command_frames), None, 0


class Worker(QThread):
    frame = Signal(QImage)
    status = Signal(dict)
    recorded = Signal(int, int, bool)   # count, target, finished
    action_logged = Signal(str)
    error = Signal(str)                 # "" clears the error state

    def __init__(self, settings, dry: bool = False):
        super().__init__()
        self.settings = settings
        self.dry = dry
        self.control_on = True
        self.show_landmarks = settings.show_landmarks
        self._alive = True
        self._retry = threading.Event()
        self._rebuild = True
        self._reload = True
        self._collect = None

    # ---- called from the UI thread
    def set_settings(self, s):
        self.settings = s
        self.show_landmarks = s.show_landmarks
        self._rebuild = True

    def reload_model(self):
        self._reload = True

    def retry(self):
        self._retry.set()

    def collect_start(self, pose, hand, n, participant, path=None):
        self._collect = dict(pose=pose, hand=hand, n=n, participant=participant, rows=[],
                             path=str(path or paths.DATA), stop=False)

    def collect_stop(self):
        if self._collect:
            self._collect["stop"] = True

    def collect_cancel(self):
        # stop and throw the samples away
        if self._collect:
            self._collect["cancel"] = self._collect["stop"] = True

    def stop(self):
        self._alive = False
        self._retry.set()
        self.wait(3000)

    # ---- thread body
    def _open(self, idx, fast=False):
        cap = cv2.VideoCapture(idx, cv2.CAP_DSHOW)
        # measured on the team laptop: 720p caps at 10 fps, 640x480 MJPG gives 30
        cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        cap.set(cv2.CAP_PROP_FPS, 30)
        if fast:  # measured on the team laptop at night: auto exposure gives 15 fps, exposure -6 (~1/64 s) gives 30
            cap.set(cv2.CAP_PROP_AUTO_EXPOSURE, 0.25)
            cap.set(cv2.CAP_PROP_EXPOSURE, -6)
        else:  # the driver keeps a fixed exposure across opens, so ask for auto again
            cap.set(cv2.CAP_PROP_AUTO_EXPOSURE, 0.75)
        if cap.isOpened() and cap.read()[0]:
            return cap
        cap.release()
        return None

    @staticmethod
    def _close(cap):
        # the driver keeps a fixed exposure after the app exits (black image in other apps), so hand it back on auto
        cap.set(cv2.CAP_PROP_AUTO_EXPOSURE, 0.75)
        cap.release()

    def _wait(self, sec):
        self._retry.wait(sec)
        self._retry.clear()

    def _finish_collect(self):
        c, self._collect = self._collect, None
        if c["rows"] and not c.get("cancel"):
            dataset.append(c["path"], c["participant"], c["hand"], c["pose"], c["rows"])
        self.recorded.emit(len(c["rows"]), c["n"], True)

    def run(self):
        ctrl = OSController(dry=self.dry)
        cap = tracker = model = None
        cam_idx = cam_fast = conf = None
        roles = {}
        last_t = time.perf_counter()
        fps = 0.0
        level = ctrl.level
        fsm_paused = False
        was_on = True
        err_shown = False
        last_action = ""
        while self._alive:
            try:
                s = self.settings
                if tracker is None or conf != s.detection_confidence:
                    if tracker:
                        tracker.close()
                    tracker, conf = HandTracker(s), s.detection_confidence
                tracker.swap_labels = s.mirror  # Tasks HandLandmarker labels come out inverted on our mirrored frame (seen on a real camera)
                if self._rebuild:
                    self._rebuild = False
                    roles = {"mouse": _Role(s, MouseFSM(s)), "volume": _Role(s, VolumeFSM(s))}
                    if not self.dry:
                        roles["mouse"].fsm.where = ctrl.cursor
                if self._reload:
                    self._reload = False
                    model = pose_model.load(str(paths.MODEL)) if paths.MODEL.exists() else None
                if cap is not None and (cam_idx, cam_fast) != (s.camera_index, s.fast_camera):
                    self._close(cap)
                    cap = None
                if cap is None:
                    cam_idx, cam_fast = s.camera_index, s.fast_camera
                    cap = self._open(cam_idx, cam_fast)
                    if cap is None:
                        err_shown = True
                        self.error.emit(f"Camera {cam_idx} did not open. Check that no other app is using it.")
                        self._wait(1.5)
                        continue
                ok, bgr = cap.read()
                if not ok:
                    cap.release()
                    cap = None
                    err_shown = True
                    self.error.emit("The camera stopped sending frames.")
                    self._wait(0.5)
                    continue
                if err_shown:
                    err_shown = False
                    self.error.emit("")
                if s.mirror:
                    bgr = cv2.flip(bgr, 1)
                t0 = time.perf_counter()
                hands = tracker.process(bgr)
                by = {}
                for h in hands:
                    if h.label not in by or h.score > by[h.label].score:
                        by[h.label] = h
                other = "Left" if s.mouse_hand == "Right" else "Right"
                now = time.monotonic()
                collecting = self._collect is not None
                active = self.control_on and not collecting
                if was_on and not self.control_on:
                    ctrl.release()
                was_on = self.control_on
                info = {}
                for role, label in (("mouse", s.mouse_hand), ("volume", other)):
                    r, hand = roles[role], by.get(label)
                    if hand is None:
                        r.reset(s)
                        acts, info[role] = r.fsm.update(None, None, now), None
                    else:
                        # one source of truth: the model alone. Falling back to the rules when it was unsure read a
                        # relaxed hand as open palm (pause) and a left fist as open palm on a scripted real-hand trace.
                        pose, pc = model.predict(hand.lm) if model is not None else rules_classify(hand.lm, s)
                        r.streak = r.streak + 1 if pose == r.last else 1
                        r.last = pose
                        stable = r.deb.update(pose)
                        # open palm on the mouse hand pauses both hands
                        frozen = role == "volume" and roles["mouse"].fsm.paused
                        acts = r.fsm.update(None if frozen else stable, hand.lm, now)
                        info[role] = dict(pose=pose, conf=float(pc), edge=frame_edge(hand.lm), streak=min(r.streak, r.deb.n_command if pose in COMMAND_POSES else r.n), n=r.deb.n_command if pose in COMMAND_POSES else r.n)
                        if _LOG:  # GESTUREOS_LOG=path: per-frame trace for tuning gestures on real hands
                            _LOG.write(json.dumps(dict(t=round(now, 3), role=role, pose=pose, stable=stable, conf=round(float(pc), 2),
                                d8=round(features.tip_distance(hand.lm, 4, 8), 3), d12=round(features.tip_distance(hand.lm, 4, 12), 3),
                                x=round(float(hand.lm[5, 0]), 4), y=round(float(hand.lm[5, 1]), 4), fps=round(fps, 1),
                                lm=hand.lm.round(4).tolist(),  # all 21 landmarks, so a trace can be replayed through any classifier
                                acts=[type(a).__name__ for a in acts])) + "\n")
                    for a in acts:
                        if isinstance(a, Paused):
                            fsm_paused = a.on
                        if isinstance(a, SetVolume):
                            level = a.level
                        if active:
                            ctrl.apply(a)
                            name = LOGGED.get(type(a)) or ("Paused" if isinstance(a, Paused) and a.on else
                                                           "Resumed" if isinstance(a, Paused) else None)
                            if isinstance(a, Letter):
                                name = LETTER_ACTIONS.get(a.ch, "Letter not clear, draw it bigger")
                            if isinstance(a, ToggleMute):
                                name = "Muted" if ctrl.muted else "Unmuted"
                            if name:
                                last_action = name
                                self.action_logged.emit(name)
                c = self._collect
                if c:
                    # MediaPipe flips the left/right label on side views (seen on pinches), so a lone hand counts
                    h = by.get(c["hand"]) or (hands[0] if len(hands) == 1 else None)
                    if h is not None:
                        c["rows"].append(features.extract(h.lm))
                    done = len(c["rows"]) >= c["n"] or c["stop"]
                    self.recorded.emit(len(c["rows"]), c["n"], False)
                    if done:
                        self._finish_collect()
                ms = (time.perf_counter() - t0) * 1000
                dt = time.perf_counter() - last_t
                last_t = time.perf_counter()
                fps = fps * 0.9 + (1 / dt if dt > 0 else 0) * 0.1
                self.frame.emit(to_qimage(bgr, hands, self.show_landmarks, roles["mouse"].fsm.stroke if active else None))
                self.status.emit(dict(
                    fps=fps, ms=ms, n_hands=len(hands), mouse=info.get("mouse"), volume=info.get("volume"),
                    level=level, paused=fsm_paused or not self.control_on, control_on=self.control_on,
                    collecting=collecting, last_action=last_action, drawing=roles["mouse"].fsm.stroke is not None,
                    model="trained" if model is not None else "rules", res=(bgr.shape[1], bgr.shape[0]),
                    cam=cam_idx))
            except Exception as e:
                traceback.print_exc()
                if cap is not None:
                    cap.release()
                    cap = None
                err_shown = True
                self.error.emit(f"{type(e).__name__}: {e}")
                self._wait(1.0)
        try:
            ctrl.release()
            if cap is not None:
                self._close(cap)
            if tracker is not None:
                tracker.close()
        except Exception:
            pass
