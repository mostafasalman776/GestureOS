"""MediaPipe hand tracking. Uses mediapipe.solutions.hands, or Tasks HandLandmarker when solutions is gone."""
import math
import sys
import time
from collections import Counter, deque
import urllib.request
from dataclasses import dataclass, replace

import cv2
import numpy as np

from .paths import HAND_TASK

TASK_URL = "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/latest/hand_landmarker.task"


@dataclass
class Hand:
    label: str          # "Right" / "Left" = the user's real hand
    lm: np.ndarray      # (21, 3)
    score: float


class LabelFilter:
    """Stable Left/Right. Two hands: by image side. One hand: majority of the last 10 raw labels."""

    def __init__(self):
        self.votes, self.seen = deque(maxlen=10), -1e9

    def __call__(self, hands, right_on_right, now):
        if now - self.seen > 0.5:
            self.votes.clear()
        if hands:
            self.seen = now
        if len(hands) == 2:
            # mirrored frame: the user's right hand is on the right; unmirrored it is on the left
            a, b = sorted(hands, key=lambda h: h.lm[0, 0])
            ra, rb = ("Left", "Right") if right_on_right else ("Right", "Left")
            return [replace(a, label=ra), replace(b, label=rb)]
        if len(hands) == 1:
            self.votes.append(hands[0].label)
            n = Counter(self.votes)
            label = max(n, key=lambda k: (n[k], k == hands[0].label))  # tie: newest
            return [replace(hands[0], label=label)]
        return hands


def find_faces(cascade, bgr):
    """Face boxes as (x0, y0, x1, y1) in 0..1 frame coords."""
    small = cv2.cvtColor(cv2.resize(bgr, None, fx=0.5, fy=0.5), cv2.COLOR_BGR2GRAY)
    h, w = small.shape
    return [(x / w, y / h, (x + fw) / w, (y + fh) / h)
            for x, y, fw, fh in cascade.detectMultiScale(small, 1.2, 5, minSize=(40, 40))]


_FACE_PASS = 0.6  # s a hand seen off the face may stay on it (a hand passing in front of the face)


def drop_faces(hands, faces, before=(), now=0.0):
    """MediaPipe sometimes reads a face as a hand: drop a hand whose landmarks centre sits on a face.
    `before` is [(cx, cy, t_off_face)] from last frame. A hand that was seen off any face within
    _FACE_PASS s is kept: Haar also fires on a fist, and a hand passing in front of the face was dropped.
    Returns (hands, new before). A face read as a hand is never off the face, so it stays dropped."""
    keep, after = [], []
    for h in hands:
        cx, cy = h.lm[:, 0].mean(), h.lm[:, 1].mean()
        on = any(x0 <= cx <= x1 and y0 <= cy <= y1 for x0, y0, x1, y1 in faces)
        off_t = now if not on else max((t for bx, by, t in before if abs(cx - bx) < 0.1 and abs(cy - by) < 0.1),
                                       default=None)
        if off_t is None or now - off_t > _FACE_PASS:
            print(f"{now:.2f} face filter dropped a hand at {cx:.2f},{cy:.2f}", file=sys.stderr)
            continue
        keep.append(h)
        after.append((cx, cy, off_t))
    return keep, after


_COAST = 1.0  # s a lost hand is followed by optical flow before it counts as gone
_EDGE = 0.04  # a hand last seen this close to the frame border has left the frame, not blurred
_STILL = 0.003  # flow per frame below this: nothing is moving there, so the hand is gone (a still hand is not blurred)


def at_edge(lm):
    return lm[:, 0].min() < _EDGE or lm[:, 1].min() < _EDGE or lm[:, 0].max() > 1 - _EDGE or lm[:, 1].max() > 1 - _EDGE


def flow_shift(prev, gray, lm):
    """Median image motion (dx, dy in 0..1 frame units) inside the hand's box, or None.
    Optical flow follows a blurred hand that MediaPipe can no longer read."""
    h, w = gray.shape
    x0, y0 = np.clip(lm[:, :2].min(0) - 0.03, 0, 1)
    x1, y1 = np.clip(lm[:, :2].max(0) + 0.03, 0, 1)
    gx, gy = np.meshgrid(np.linspace(x0 * (w - 1), x1 * (w - 1), 8), np.linspace(y0 * (h - 1), y1 * (h - 1), 8))
    pts = np.stack([gx.ravel(), gy.ravel()], 1).astype(np.float32).reshape(-1, 1, 2)
    nxt, ok, _ = cv2.calcOpticalFlowPyrLK(prev, gray, pts, None, winSize=(21, 21), maxLevel=3)
    ok = ok.ravel() == 1
    if ok.sum() < 8:
        return None
    dx, dy = np.median((nxt - pts).reshape(-1, 2)[ok], 0)
    return dx / w, dy / h


class HandTracker:
    def __init__(self, settings, swap_labels: bool = False):
        # MediaPipe assumes a mirrored (selfie) image; on an unmirrored frame the labels are inverted.
        self.swap_labels = swap_labels
        self._labels = LabelFilter()
        self._faces, self._face_boxes, self._n = cv2.CascadeClassifier(
            cv2.data.haarcascades + "haarcascade_frontalface_default.xml"), [], 0
        self._before, self._gray, self._last = [], None, {}
        conf = settings.detection_confidence
        import mediapipe as mp
        self._mp = mp
        self._sol = getattr(mp, "solutions", None)
        if self._sol is not None and hasattr(self._sol, "hands"):
            self._hands = self._sol.hands.Hands(
                max_num_hands=2, min_detection_confidence=conf, min_tracking_confidence=0.5)
            self._task = None
        else:
            from mediapipe.tasks import python as mpt
            from mediapipe.tasks.python import vision
            if not HAND_TASK.exists():
                HAND_TASK.parent.mkdir(parents=True, exist_ok=True)
                urllib.request.urlretrieve(TASK_URL, HAND_TASK)
            # presence/tracking at 0.5 (MediaPipe default): at 0.7 a fast hand in dim light (blurred, 10 fps)
            # was dropped for 0.2-2 s while still in view (trace 2026-12-13: 31 dropouts, hand 2.4x faster before them)
            opts = vision.HandLandmarkerOptions(
                base_options=mpt.BaseOptions(model_asset_path=str(HAND_TASK)),
                running_mode=vision.RunningMode.VIDEO, num_hands=2,
                min_hand_detection_confidence=conf, min_hand_presence_confidence=0.5, min_tracking_confidence=0.5)
            self._task = vision.HandLandmarker.create_from_options(opts)
            self._hands = None

    def _flip(self, label: str) -> str:
        return label if not self.swap_labels else ("Left" if label == "Right" else "Right")

    def process(self, bgr) -> list[Hand]:
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        out = []
        if self._hands is not None:
            res = self._hands.process(rgb)
            for lms, hd in zip(res.multi_hand_landmarks or [], res.multi_handedness or []):
                c = hd.classification[0]
                lm = np.array([[p.x, p.y, p.z] for p in lms.landmark], dtype=float)
                out.append(Hand(self._flip(c.label), lm, float(c.score)))
        else:
            img = self._mp.Image(image_format=self._mp.ImageFormat.SRGB, data=np.ascontiguousarray(rgb))
            # VIDEO mode rejects a timestamp that is not strictly increasing
            self._ts = max(int(time.monotonic() * 1000), getattr(self, '_ts', -1) + 1)
            res = self._task.detect_for_video(img, self._ts)
            for lms, cats in zip(res.hand_landmarks, res.handedness):
                lm = np.array([[p.x, p.y, p.z] for p in lms], dtype=float)
                out.append(Hand(self._flip(cats[0].category_name), lm, float(cats[0].score)))
        if out:
            self._n += 1
            if self._n % 3 == 1 or len(out) > len(self._before):  # faces barely move; look at once for a new hand
                self._face_boxes = find_faces(self._faces, bgr)
        out, self._before = drop_faces(out, self._face_boxes, self._before, time.monotonic())
        return self._coast(self._labels(out, self.swap_labels, time.monotonic()), bgr)

    def _coast(self, hands, bgr):
        """Blur in a dark room makes MediaPipe lose a moving hand while it is still in view. Until it finds
        the hand again (at most _COAST s), move the hand's last landmarks with the image motion, so the
        cursor keeps following. The shape stays the last one read, so no new command fires."""
        gray = cv2.cvtColor(cv2.resize(bgr, (320, 240)), cv2.COLOR_BGR2GRAY)
        prev, self._gray, now = self._gray, gray, time.monotonic()
        for h in hands:
            self._last[h.label] = (h, now)
        out = list(hands)
        for label, (h, seen) in list(self._last.items()):
            if any(o.label == label for o in hands):
                continue
            d = None if prev is None or now - seen > _COAST or at_edge(h.lm) else flow_shift(prev, gray, h.lm)
            if d is None or math.hypot(*d) < _STILL:
                # left the frame (last seen at its edge, or nothing moving where it was): gone, not blurred
                del self._last[label]
                continue
            h = replace(h, lm=h.lm + (d[0], d[1], 0.0), score=0.0)
            self._last[label] = (h, seen)
            out.append(h)
        return out

    def close(self):
        for o in (self._hands, self._task):
            if o is not None:
                o.close()
