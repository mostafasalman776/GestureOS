import csv
import os

import numpy as np

from .features import FEATURE_LEN

HEADER = ["participant", "hand", "pose"] + [f"f{i}" for i in range(FEATURE_LEN)]


def append(path, participant, hand, pose, rows):
    new = not os.path.exists(path)
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "a", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        if new:
            w.writerow(HEADER)
        for r in rows:
            w.writerow([participant, hand, pose, *map(float, r)])


def _rows(path):
    if not os.path.exists(path):
        return []
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.reader(f))[1:]


def load(path):
    rows = _rows(path)
    X = np.array([r[3:] for r in rows], dtype=float).reshape(-1, FEATURE_LEN)
    return X, np.array([r[2] for r in rows]), np.array([r[0] for r in rows])


def counts(path):
    seen = {}
    for r in _rows(path):
        n, people = seen.get(r[2], (0, set()))
        seen[r[2]] = (n + 1, people | {r[0]})
    return {p: (n, len(people)) for p, (n, people) in seen.items()}
