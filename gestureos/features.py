import numpy as np

FEATURE_LEN = 72  # 63 normalized coords + 5 angles + 4 tip distances
# (a, joint, b): angle at the middle landmark. Order: thumb, index, middle, ring, pinky.
_JOINTS = [(2, 3, 4), (5, 6, 7), (9, 10, 11), (13, 14, 15), (17, 18, 19)]


def palm_size(lm) -> float:
    return float(np.linalg.norm(lm[0, :2] - lm[9, :2]))


def tip_distance(lm, a, b) -> float:
    return float(np.linalg.norm(lm[a, :2] - lm[b, :2])) / palm_size(lm)


def normalize(lm) -> np.ndarray:
    return (lm - lm[0]) / palm_size(lm)


def bend_angles(lm) -> np.ndarray:
    """Angle in radians at each finger joint; about pi when straight, small when folded."""
    out = []
    for a, j, b in _JOINTS:
        u, v = lm[a] - lm[j], lm[b] - lm[j]
        cos = u @ v / (np.linalg.norm(u) * np.linalg.norm(v) + 1e-9)
        out.append(np.arccos(np.clip(cos, -1, 1)))
    return np.array(out)


def extract(lm) -> np.ndarray:
    n = normalize(np.asarray(lm, dtype=float))
    dists = [tip_distance(n, 4, t) for t in (8, 12, 16, 20)]
    return np.concatenate([n.ravel(), bend_angles(n), dists])
