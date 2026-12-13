import math
from dataclasses import dataclass

from .features import bend_angles, tip_distance
from .letters import recognize
from .poses import pinky_up, thumb_out, thumb_side, thumbs_up


@dataclass(frozen=True)
class Move:
    x: float
    y: float


@dataclass(frozen=True)
class LeftClick: pass


@dataclass(frozen=True)
class DoubleClick: pass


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
class PlayPause: pass


@dataclass(frozen=True)
class SeekForward: pass


@dataclass(frozen=True)
class SeekBack: pass


@dataclass(frozen=True)
class Letter:
    ch: str | None  # None: drawn but not clear enough to act on


@dataclass(frozen=True)
class Paused:
    on: bool


COMMAND_POSES = ("pinch_index", "pinch_middle", "two_fingers")  # act on the world, so they confirm slower
READY_POSES = ("point", "volume", "two_fingers")  # index finger up: the user means to aim, so a pinch may start


class Debouncer:
    def __init__(self, n, n_command=None):
        self.n, self.n_command = n, n_command or n
        self.stable, self._cand, self._k = None, None, 0

    def update(self, pose):
        self._k = self._k + 1 if pose == self._cand else 1
        self._cand = pose
        if self._k >= (self.n_command if pose in COMMAND_POSES else self.n):
            self.stable = pose
        return self.stable


_BETA = 0.5  # coords are 0..1, so beta must be far larger than the usual pixel-space 0.007-0.02
_STRAIGHT = 2.3  # rad, same as the rules classifier
_LIKE_HOLD = 0.3  # s of thumbs up on the volume hand for media play / pause
_SEEK_REPEAT = 0.5  # s between video skips while the thumb stays sideways (first skip after _LIKE_HOLD)
_VOL_STEP = 0.05  # volume moves in 5 % steps
_VOL_ROLLBACK = 0.3  # s of level to undo when the volume pose ends
_SCROLL_DEAD = 0.015  # frame height around the start point that does not scroll
_SCROLL_RATE = 250  # clicks per second for each frame height past the dead zone
_MOVE_DEAD = 0.002  # per-frame hand delta (mouse_area units) treated as tremor
_SPEED_REF = 0.5  # area units/s that map 1:1; slower is finer (down to 0.6x), faster is coarser (up to 3x)
_FIST_BOOST = 2.0  # pointer gain multiplier while the hand is closed
_UNDO = 0.3  # s of cursor motion undone when a command pose freezes it: the thumb moving in drags the hand
_DRAW_FRAMES = 3  # frames the pinky must be up to start a letter
_DRAW_END = 0.3  # s the pinky must stay folded to end a letter; shorter dips are part of drawing
_DRAW_MIN = 0.08  # frame widths of pinky travel below which a stroke is a twitch, not a letter
_RESUME_HOLD = 0.3  # s of another pose before a pause ends
_SWALLOW = 1.0  # s after a right click in which a pinch start is ignored


class OneEuro:
    """1 euro filter (Casiez et al., CHI 2012): steady when slow, little lag when fast."""

    def __init__(self):
        self.reset()

    def reset(self):
        self.t = self.x = self.dx = None

    @staticmethod
    def _alpha(cutoff, dt):
        return 1 / (1 + 1 / (2 * math.pi * cutoff) / dt)

    def __call__(self, x, t, min_cutoff, beta, d_cutoff=1.0):
        if self.t is None or t <= self.t:
            if self.t is None:
                self.t, self.x, self.dx = t, x, 0.0
            return self.x
        dt = t - self.t
        dx = (x - self.x) / dt
        self.dx += self._alpha(d_cutoff, dt) * (dx - self.dx)
        self.x += self._alpha(min_cutoff + beta * abs(self.dx), dt) * (x - self.x)
        self.t = t
        return self.x


def frame_edge(lm, margin=0.03):
    """Which camera frame edge the hand is touching ('left', 'right', 'top', 'bottom') or None."""
    x, y = lm[:, 0], lm[:, 1]
    for name, hit in (("left", x.min() < margin), ("right", x.max() > 1 - margin),
                      ("top", y.min() < margin), ("bottom", y.max() > 1 - margin)):
        if hit:
            return name
    return None


class MouseFSM:
    def __init__(self, settings):
        self.s = settings
        self.fx, self.fy = OneEuro(), OneEuro()
        self.paused = False
        self.cur = None  # cursor (0..1); kept when the hand leaves, so the next move carries on from it
        self.where = None  # optional () -> (x, y) 0..1 of the real cursor, read when the hand comes back
        self._clear()

    def _clear(self):
        self.pinching = self.drag = self.mid_fired = False
        self.prev_t = 0.0
        self.pinch_t = self.mid_t = self.two_t = self.scroll_y = None
        self.scroll_t, self.scroll_acc = None, 0.0
        self.cool_until = self.swallow_until = 0.0
        self.click_t, self.click_at = None, None
        self.ready_t = -1e9
        self.prev = None  # last filtered hand position; None = re-anchor without moving the cursor
        self.trail = []  # (t, cursor) of recent moves, for the undo on freeze
        self.wake_t = None
        self.stroke, self.pk, self.npk = None, 0, None  # pinky letter being drawn (frame coords), up frames, folded since
        self.fx.reset()
        self.fy.reset()

    def _draw(self, lm, t):
        """Pinky up alone draws a letter with the pinky tip; folding it reads the letter. None = not drawing."""
        # once drawing, only the pinky counts: the ring finger lifts with it for a few frames mid-letter,
        # and that used to end the stroke halfway (scripted trace: 1-4 frame gaps, all from the other fingers)
        up = pinky_up(lm) if self.stroke is None else bool(bend_angles(lm)[4] > _STRAIGHT)
        if self.stroke is None:
            self.pk = self.pk + 1 if up else 0
            if self.pk < _DRAW_FRAMES:
                return None
            self.stroke, self.npk = [], None
        self.prev = None  # the cursor holds while drawing and re-anchors after
        if up:
            self.npk = None
            self.stroke.append((float(lm[20, 0]), float(lm[20, 1])))
            return []
        self.npk = t if self.npk is None else self.npk  # when the pinky folded
        if t - self.npk < _DRAW_END:
            return []
        stroke, self.stroke, self.pk = self.stroke, None, 0
        if sum(math.dist(a, b) for a, b in zip(stroke, stroke[1:])) < _DRAW_MIN:
            return []
        self.cool_until = t + self.s.command_cooldown
        return [Letter(recognize(stroke)[0])]

    def update(self, pose, lm, t):
        if pose == "two_fingers" and lm is not None and thumb_out(lm):
            pose = "point"  # thumb out with two fingers is a relaxed move pose, scroll needs the thumb tucked
        if pose == "open_palm" and lm is not None and not self.paused and not (bend_angles(lm)[1:] > _STRAIGHT).all():
            # the model says open palm for 2-3 frames while the pinky rises out of a fist, which paused the
            # start of every letter; a real open palm has all four fingers straight
            pose = "none"
        acts, s = [], self.s
        if lm is None or pose is None:
            if self.drag:
                acts.append(DragEnd())
            self._clear()
            return acts
        if not self.pinching and not self.paused:
            drawn = self._draw(lm, t)
            if drawn is not None:
                return drawn
        if self.pinching and (pose == "open_palm" or tip_distance(lm, 4, 8) > s.pinch_release):
            if self.drag:
                acts.append(DragEnd())
            elif self.click_t is not None and t - self.click_t <= s.double_click_window and \
                    (self.click_at is None or math.dist(self.cur, self.click_at) < 0.03):  # two clicks far apart stay two clicks
                # a hand cannot pinch twice inside the OS double-click time, so send the pair ourselves,
                # back on the spot of the first click
                acts += [Move(*self.click_at), DoubleClick()] if self.click_at else [DoubleClick()]
                self.click_t = None
            else:
                acts.append(LeftClick())
                self.click_t, self.click_at = t, self.cur
            self.pinching = self.drag = False
            self.cool_until = t + s.command_cooldown
        if self.paused:
            # resuming needs another pose held: one flicker of point while the palm was up ended the pause
            # (trace 2026-12-13: paused and resumed 8 times in 6 s)
            self.wake_t = None if pose == "open_palm" else (t if self.wake_t is None else self.wake_t)
            if self.wake_t is None or t - self.wake_t < _RESUME_HOLD:
                return acts
            self.paused, self.wake_t = False, None
            self.fx.reset()  # restart smoothing so the cursor does not glide
            self.fy.reset()
            self.prev = None
            acts.append(Paused(False))
        elif pose == "open_palm":
            self.paused = True
            return acts + [Paused(True)]
        # armed by the label, or by the shape itself: index straight and apart from the thumb. The model
        # often keeps saying pinch_index between pinches, and then the label alone never armed a click.
        if pose in READY_POSES or (bend_angles(lm)[1] > _STRAIGHT and tip_distance(lm, 4, 8) > s.pinch_release):
            self.ready_t = t
        # the model often says "none" for a real pinch (trace 2026-12-13: most missed clicks), so an unlabelled
        # hand whose thumb touches a mostly open index counts too. A closing fist also reads "none" with the
        # thumb on the index, but its index is curled: bend < 1.6 rad in 75 % of fist frames, > 2.2 in 95 % of pinches
        touching = pose == "none" and tip_distance(lm, 4, 8) <= s.pinch_distance and bend_angles(lm)[1] > 2.0
        if not self.pinching and (pose == "pinch_index" or touching) and t >= self.cool_until and t >= self.swallow_until \
                and t - self.ready_t <= s.arm_window and tip_distance(lm, 4, 8) <= s.pinch_release:
            self.pinching, self.pinch_t = True, t
        if self.pinching and not self.drag and t - self.pinch_t >= s.drag_after:
            self.drag = True
            acts.append(DragStart())
        if pose == "pinch_middle" and not self.pinching:
            self.mid_t = t if self.mid_t is None else self.mid_t
            if not self.mid_fired and t - self.mid_t >= s.command_hold and t >= self.cool_until:
                self.mid_fired = True
                self.cool_until = t + s.command_cooldown
                self.swallow_until = t + _SWALLOW
                acts.append(RightClick())
        else:
            self.mid_t, self.mid_fired = None, False
        # Heisenberg effect: the pinch itself moves the hand, so freeze the cursor until it is a drag
        frozen = (self.pinching and not self.drag) or pose in ("pinch_middle", "two_fingers")
        if frozen:
            if self.prev is not None and pose != "two_fingers":  # it was moving until this frame
                # undo only the motion made while the thumb closed in: a fixed 0.3 s also undid the aim of a hand
                # still travelling to the button, so clicks landed short of it
                k = 3 if pose == "pinch_middle" else 2  # trail field: thumb to middle tip, or to index tip
                d = tip_distance(lm, 4, 12 if k == 3 else 8)
                back, last = None, d
                for e in reversed([e for e in self.trail if t - e[0] <= _UNDO]):  # walk back up the thumb's descent
                    if e[k] <= last + 0.005:
                        break
                    back, last = e[1], e[k]
                if back is not None and back != self.cur:
                    # never pull back along the way the hand was travelling before the thumb moved: that was
                    # the aim, and undoing it landed clicks short of the button (trace 2026-12-13: half the approach)
                    ax, ay = back[0] - self.trail[0][1][0], back[1] - self.trail[0][1][1]
                    px, py = back[0] - self.cur[0], back[1] - self.cur[1]
                    along = (px * ax + py * ay) / (ax * ax + ay * ay) if ax or ay else 0.0
                    if along < 0:
                        back = (back[0] - along * ax, back[1] - along * ay)
                    self.cur = back
                    acts.append(Move(*self.cur))
            self.trail = []
            self.prev = None  # keep the cursor where it is (a drag must not jump), restart the deltas
        else:
            x0, y0, x1, y1 = s.mouse_area
            # not clamped to the area: the pointer is relative, so the hand keeps moving it anywhere in the frame
            rx = (lm[5, 0] - x0) / (x1 - x0)
            ry = (lm[5, 1] - y0) / (y1 - y0)
            mc = 0.5 + (1 - s.smoothing) * 2.5
            h = (self.fx(rx, t, mc, _BETA), self.fy(ry, t, mc, _BETA))
            anchored = self.prev is not None
            if not anchored and self.where is not None:
                self.cur = self.where()  # carry on from the real cursor, even if the touchpad moved it
            if self.cur is None:
                self.cur = tuple(min(max(c, 0.0), 1.0) for c in h)  # very first frame: absolute position
            elif anchored and t > self.prev_t:
                dx, dy = h[0] - self.prev[0], h[1] - self.prev[1]
                d = math.hypot(dx, dy)
                if d >= _MOVE_DEAD:
                    gain = s.pointer_speed * min(max(d / (t - self.prev_t) / _SPEED_REF, 0.6), 3.0)
                    if pose == "fist":
                        gain *= _FIST_BOOST  # closed hand = travel; index up stays at normal speed to aim and click
                    self.cur = tuple(min(max(c + gain * v, 0.0), 1.0) for c, v in zip(self.cur, (dx, dy)))
                else:
                    h = self.prev  # keep the anchor so a slow steady move adds up instead of being eaten as tremor
            if h is not self.prev:
                self.prev, self.prev_t = h, t
            self.trail = [e for e in self.trail if t - e[0] <= 2 * _UNDO] + [(t, self.cur, tip_distance(lm, 4, 8), tip_distance(lm, 4, 12))]
            acts.append(Move(*self.cur))
        if pose == "two_fingers" and not self.pinching:
            self.two_t = t if self.two_t is None else self.two_t
            # the debounced pose lags the hand: while the fingers fold into a fist the tips drop and read as
            # scroll down, so scroll only while index and middle are straight in this very frame
            straight = bool((bend_angles(lm)[1:3] > _STRAIGHT).all())
            if not straight:
                self.scroll_acc = 0.0
            elif t - self.two_t >= s.command_hold and t >= self.cool_until:
                # joystick: the hand's offset from where scrolling started sets a speed that keeps going
                y = (lm[8, 1] + lm[12, 1]) / 2  # fingertips: tilting the two fingers is enough, the hand need not travel
                if self.scroll_y is None:
                    self.scroll_y, self.scroll_t, self.scroll_acc = y, t, 0.0
                off = self.scroll_y - y
                speed = max(abs(off) - _SCROLL_DEAD, 0) * _SCROLL_RATE * (1 if off > 0 else -1)
                if speed * self.scroll_acc <= 0:
                    self.scroll_acc = 0.0  # direction changed or back in the dead zone: drop the leftover
                self.scroll_acc += speed * (t - self.scroll_t)
                self.scroll_t = t
                clicks = int(self.scroll_acc)
                if clicks:
                    self.scroll_acc -= clicks
                    acts.append(Scroll(clicks))
        else:
            self.two_t = self.scroll_y = None
        return acts


class VolumeFSM:
    """Volume in 5 % steps with hysteresis so a held hand keeps one level, and on leaving the pose the
    level goes back to where it was 0.3 s earlier: closing the fingers to stop would otherwise lower it."""

    def __init__(self, settings):
        self.s = settings
        self.level = None
        self.sent = None
        self.fist_t = None
        self.fired = False
        self.hist = []  # (t, level sent)
        self.was_volume = False
        self.like_t, self.liked = None, False
        self.seek_side, self.seek_next = 0, None

    def update(self, pose, lm, t):
        acts = []
        if pose is not None and lm is not None and thumbs_up(lm):
            pose = "thumbs_up"  # the model reads it as a fist, which would mute
        side = thumb_side(lm) if pose not in (None, "thumbs_up") and lm is not None else 0
        if side:
            pose = "seek"  # the model reads it as a fist, which would mute
            if side != self.seek_side:
                self.seek_side, self.seek_next = side, t + _LIKE_HOLD
            if t >= self.seek_next:
                # mirrored frame: image right is the user's right
                acts.append(SeekForward() if (side > 0) == self.s.mirror else SeekBack())
                self.seek_next = t + _SEEK_REPEAT
        else:
            self.seek_side = 0
        if pose == "thumbs_up":
            self.like_t = t if self.like_t is None else self.like_t
            if not self.liked and t - self.like_t >= _LIKE_HOLD:
                self.liked = True
                acts.append(PlayPause())
        else:
            self.like_t, self.liked = None, False
        if pose == "fist":
            if self.fist_t is None:
                self.fist_t = t
            if not self.fired and t - self.fist_t >= self.s.mute_hold:
                self.fired = True
                acts.append(ToggleMute())
        else:
            self.fist_t, self.fired = None, False
        if pose == "volume" and lm is not None:
            b = bend_angles(lm)
            if not (b[1] > _STRAIGHT and (b[2:] < _STRAIGHT).all()):
                pose = "none"  # the model said volume for an open or closed hand; only index up, the rest folded
        if pose == "volume" and lm is not None:
            s = self.s
            raw = (tip_distance(lm, 4, 8) - s.volume_closed) / (s.volume_open - s.volume_closed)
            raw = min(max(raw, 0.0), 1.0)
            self.level = raw if self.level is None else s.smoothing * self.level + (1 - s.smoothing) * raw
            step = _VOL_STEP * round(self.level / _VOL_STEP)
            if self.sent is None or abs(self.level - self.sent) >= _VOL_STEP * 0.75:
                if step != self.sent:
                    self.sent = step
                    acts.append(SetVolume(step))
            self.hist = [(ht, hl) for ht, hl in self.hist if t - ht <= 1.0] + [(t, self.sent)]
            self.was_volume = True
        elif self.was_volume:
            self.was_volume, self.level = False, None
            last = self.hist[-1][0] if self.hist else t
            before = [hl for ht, hl in self.hist if last - ht >= _VOL_ROLLBACK]
            if before and before[-1] != self.sent:
                self.sent = before[-1]
                acts.append(SetVolume(self.sent))
            self.hist = []
        return acts
