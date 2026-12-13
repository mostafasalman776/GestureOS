"""Letters drawn with the pinky, read by a $1-style template matcher (Wobbrock et al., UIST 2007).

No rotation step: M and W, or N and Z, are rotations of each other, so the angle has to count.
"""
import math

N = 64  # points per resampled stroke

# one stroke each, in screen coords (y grows down), drawn the way people usually draw them
_SHAPES = {
    "B": [(0, 1), (0, 0), (0.5, 0), (0.75, 0.08), (0.8, 0.25), (0.75, 0.42), (0.5, 0.5), (0.05, 0.5),
          (0.55, 0.5), (0.8, 0.58), (0.85, 0.75), (0.8, 0.92), (0.55, 1), (0, 1)],
    "S": [(0.8, 0.1), (0.5, 0), (0.2, 0.1), (0.2, 0.35), (0.5, 0.5), (0.8, 0.65), (0.8, 0.9), (0.5, 1), (0.2, 0.9)],
    "O": [(0.5 - 0.5 * math.sin(a / 16 * 2 * math.pi), 0.5 - 0.5 * math.cos(a / 16 * 2 * math.pi)) for a in range(17)],
    "N": [(0, 1), (0, 0), (1, 1), (1, 0)],
    "W": [(0, 0), (0.25, 1), (0.5, 0.4), (0.75, 1), (1, 0)],
    "M": [(0, 1), (0, 0), (0.5, 0.6), (1, 0), (1, 1)],
}
_SHAPES["O "] = [(1 - x, y) for x, y in _SHAPES["O"]]  # O drawn clockwise
# B drawn bumps first from the top and then up the stem, and the same path backwards; both seen on a real
# hand, and the matcher follows stroke order, so the stem-first template alone never matched them
_SHAPES["B "] = _SHAPES["B"][1:] + [(0, 0)]
_SHAPES["B  "] = _SHAPES["B "][::-1]

ACTIONS = {"B": "Opening Brave", "S": "Opening Spotify", "O": "Opening File Explorer", "N": "Opening Notepad",
           "W": "Closing the window", "M": "Minimizing the window"}
LABELS = {"B": "Brave", "S": "Spotify", "O": "File Explorer", "N": "Notepad", "W": "Close window",
          "M": "Minimize window"}
MIN_SCORE = 0.0  # the user wants the closest letter even for a crooked drawing; a straight line still acts on nothing


def _resample(pts, n=N):
    length = sum(math.dist(a, b) for a, b in zip(pts, pts[1:]))
    if length == 0:
        return [pts[0]] * n
    step, acc, out, pts = length / (n - 1), 0.0, [pts[0]], list(pts)
    i = 1
    while i < len(pts):
        d = math.dist(pts[i - 1], pts[i])
        if acc + d >= step and d > 0:
            k = (step - acc) / d
            q = (pts[i - 1][0] + k * (pts[i][0] - pts[i - 1][0]), pts[i - 1][1] + k * (pts[i][1] - pts[i - 1][1]))
            out.append(q)
            pts.insert(i, q)
            acc = 0.0
        else:
            acc += d
        i += 1
    while len(out) < n:
        out.append(pts[-1])
    return out[:n]


def _normalize(pts):
    pts = _resample(pts)
    xs, ys = [p[0] for p in pts], [p[1] for p in pts]
    w, h = max(xs) - min(xs), max(ys) - min(ys)
    big = max(w, h) or 1.0
    if min(w, h) < 0.25 * big:  # a line: stretching it to a square would make it look like anything
        w = h = big
    cx, cy = sum(xs) / len(xs), sum(ys) / len(ys)
    return [((x - cx) / w, (y - cy) / h) for x, y in pts]


_TEMPLATES = {k: _normalize(v) for k, v in _SHAPES.items()}


def recognize(stroke):
    """(letter, score 0..1) for a list of (x, y) points: always the closest letter, None only for a line."""
    if len(stroke) < 5:
        return None, 0.0
    (ax, ay), (bx, by) = stroke[0], stroke[-1]
    chord = math.dist(stroke[0], stroke[-1])
    bulge = max(abs((bx - ax) * (ay - y) - (ax - x) * (by - ay)) for x, y in stroke) / chord if chord else 1
    if bulge < 0.15 * chord:  # no letter is a straight line; that is a hand passing by
        return None, 0.0
    p = _normalize(stroke)
    best, d = min(((k, sum(math.dist(a, b) for a, b in zip(p, t)) / N) for k, t in _TEMPLATES.items()),
                  key=lambda kv: kv[1])
    score = 1 - d / (0.5 * math.sqrt(2))
    return (best.strip() if score >= MIN_SCORE else None), score
