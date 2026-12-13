import numpy as np

from .features import bend_angles, tip_distance

POSES = ["point", "pinch_index", "pinch_middle", "two_fingers", "open_palm", "fist", "volume", "none"]
_STRAIGHT = 2.3  # rad (~130 degrees); above this a finger counts as extended


def thumb_out(lm) -> bool:
    # the IP angle alone is too easy to fool, so the thumb also has to point away from the palm
    return bool(bend_angles(lm)[0] > _STRAIGHT and tip_distance(lm, 4, 5) > 0.6)


def pinky_up(lm) -> bool:
    # only the pinky straight: the pose for drawing a letter; the classifier has no class for it
    ang = bend_angles(lm)
    return bool(ang[4] > _STRAIGHT and (ang[1:4] < _STRAIGHT).all())


def thumbs_up(lm) -> bool:
    # four fingers folded, thumb away from the palm and the highest point of the hand (y grows downward);
    # checked by shape because the classifier has no such class and calls it a fist
    return bool((bend_angles(lm)[1:] < _STRAIGHT).all() and tip_distance(lm, 4, 5) > 0.6
                and lm[4, 1] < np.delete(lm[:, 1], 4).min())


def thumb_side(lm) -> int:
    """+1 thumb pointing to image right, -1 to image left, 0 otherwise: four fingers folded, thumb out
    and mostly horizontal. Checked by shape; the classifier calls it a fist."""
    # like thumbs up turned sideways: the thumb straight and its tip the outermost point of the hand, so the
    # thumb tucked across a fist (also horizontal) does not count
    dx, dy = lm[4, 0] - lm[2, 0], lm[4, 1] - lm[2, 1]
    # folded = each fingertip nearer the wrist than its knuckle; bend angles fail here because a fist turned
    # thumb-outward shows its curled fingers edge-on and they look straight (trace 2026-12-13: back fired 2 times, now 42)
    wrist = lambda i: np.hypot(*(lm[i, :2] - lm[0, :2]))
    if not (all(wrist(t) < wrist(t - 3) for t in (8, 12, 16, 20)) and thumb_out(lm) and abs(dx) > abs(dy)):
        return 0
    rest = np.delete(lm[:, 0], 4)
    return 1 if dx > 0 and lm[4, 0] > rest.max() else -1 if dx < 0 and lm[4, 0] < rest.min() else 0


def rules_classify(lm, settings):
    ang = bend_angles(lm)
    # thumb also has to point away from the palm, its IP angle alone is too easy to fool
    thumb = thumb_out(lm)
    up = tuple(bool(a > _STRAIGHT) for a in ang[1:])
    if any(up):  # a fist also brings thumb and index tips close, so pinches need a finger up
        if tip_distance(lm, 4, 8) < settings.pinch_distance:
            return "pinch_index", 1.0
        if tip_distance(lm, 4, 12) < settings.pinch_distance:
            return "pinch_middle", 1.0
    if up == (True, False, False, False):
        return ("volume" if thumb else "point"), 1.0
    pose = {
        (True, True, False, False): "two_fingers",
        (True, True, True, True): "open_palm",
        (False, False, False, False): "fist",
    }.get(up)
    return (pose, 1.0) if pose else ("none", 0.0)
