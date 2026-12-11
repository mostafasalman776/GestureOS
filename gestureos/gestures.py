from dataclasses import dataclass

from .features import tip_distance


@dataclass(frozen=True)
class Move:
    x: float
    y: float


@dataclass(frozen=True)
class LeftClick: pass


@dataclass(frozen=True)
class RightClick: pass


@dataclass(frozen=True)
class DragStart: pass


@dataclass(frozen=True)
class DragEnd: pass


@dataclass(frozen=True)
class Scroll:
    clicks: int


@dataclass(frozen=True)
class SetVolume:
    level: float


@dataclass(frozen=True)
class ToggleMute: pass


@dataclass(frozen=True)
class Paused:
    on: bool


class Debouncer:
    def __init__(self, n):
        self.n, self.stable, self._cand, self._k = n, None, None, 0

    def update(self, pose):
        self._k = self._k + 1 if pose == self._cand else 1
        self._cand = pose
        if self._k >= self.n:
            self.stable = pose
        return self.stable


_SCROLL_STEP = 0.03  # frame height per scroll click


class MouseFSM:
    def __init__(self, settings):
        self.s = settings
        self.prev = None
        self.ema = None
        self.pinch_t = None
        self.drag = False
        self.paused = False
        self.scroll_y = None

    def update(self, pose, lm, t):
        acts = []
        if lm is None or pose is None:
            if self.drag:
                acts.append(DragEnd())
            self.prev, self.pinch_t, self.drag, self.scroll_y = None, None, False, None
            return acts
        prev, self.prev = self.prev, pose
        if prev == "pinch_index" and pose != "pinch_index":
            acts.append(DragEnd() if self.drag else LeftClick())
            self.drag = False
        if self.paused:
            if pose == "open_palm":
                return acts
            self.paused, self.ema = False, None  # restart smoothing so the cursor does not glide
            acts.append(Paused(False))
        elif pose == "open_palm":
            self.paused = True
            return acts + [Paused(True)]
        entered = pose != prev
        if pose == "pinch_index":
            if entered:
                self.pinch_t = t
            elif not self.drag and t - self.pinch_t >= self.s.drag_after:
                self.drag = True
                acts.append(DragStart())
        elif pose == "pinch_middle" and entered:
            acts.append(RightClick())
        # cursor follows the hand in any finger shape; only open palm stops it
        x0, y0, x1, y1 = self.s.mouse_area
        raw = (min(max((lm[5, 0] - x0) / (x1 - x0), 0), 1), min(max((lm[5, 1] - y0) / (y1 - y0), 0), 1))
        a = self.s.smoothing
        self.ema = raw if self.ema is None else tuple(a * e + (1 - a) * r for e, r in zip(self.ema, raw))
        acts.append(Move(*self.ema))
        if pose == "two_fingers":
            y = lm[5, 1]
            if entered or self.scroll_y is None:
                self.scroll_y = y
            clicks = int((self.scroll_y - y) / _SCROLL_STEP)
            if clicks:
                self.scroll_y -= clicks * _SCROLL_STEP
                acts.append(Scroll(clicks))
        return acts


class VolumeFSM:
    def __init__(self, settings):
        self.s = settings
        self.level = None
        self.sent = None
        self.fist_t = None
        self.fired = False

    def update(self, pose, lm, t):
        acts = []
        if pose == "fist":
            if self.fist_t is None:
                self.fist_t = t
            if not self.fired and t - self.fist_t >= self.s.mute_hold:
                self.fired = True
                acts.append(ToggleMute())
        else:
            self.fist_t, self.fired = None, False
        if pose == "volume" and lm is not None:
            s = self.s
            raw = (tip_distance(lm, 4, 8) - s.volume_closed) / (s.volume_open - s.volume_closed)
            raw = min(max(raw, 0.0), 1.0)
            self.level = raw if self.level is None else s.smoothing * self.level + (1 - s.smoothing) * raw
            if self.sent is None or abs(self.level - self.sent) >= 0.01:
                self.sent = self.level
                acts.append(SetVolume(self.level))
        return acts
