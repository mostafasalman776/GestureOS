"""MediaPipe hand tracking. Uses mediapipe.solutions.hands, or Tasks HandLandmarker when solutions is gone."""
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


class HandTracker:
    def __init__(self, settings, swap_labels: bool = False):
        # MediaPipe assumes a mirrored (selfie) image; on an unmirrored frame the labels are inverted.
        self.swap_labels = swap_labels
        self._labels = LabelFilter()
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
            opts = vision.HandLandmarkerOptions(
                base_options=mpt.BaseOptions(model_asset_path=str(HAND_TASK)),
                running_mode=vision.RunningMode.VIDEO, num_hands=2,
                min_hand_detection_confidence=conf, min_tracking_confidence=0.5)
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
        return self._labels(out, self.swap_labels, time.monotonic())

    def close(self):
        for o in (self._hands, self._task):
            if o is not None:
                o.close()
