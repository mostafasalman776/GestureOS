"""Per-pose accuracy of each classifier on a scripted GESTUREOS_LOG trace.

The person holds each pose ~10 s in the order below and drops the hand out of view between poses,
so a gap in a role's frames starts the next pose. Usage: python tools/eval_trace.py trace.jsonl
"""
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from gestureos import dataset, model as pm  # noqa: E402
from gestureos.features import extract  # noqa: E402
from gestureos.poses import pinky_up, rules_classify, thumbs_up  # noqa: E402
from gestureos.settings import Settings  # noqa: E402

# (script name, label the classifier should give); pinky up, relaxed and thumbs up have no class of their own
ORDER = {
    "mouse": [("point", "point"), ("pinch_index", "pinch_index"), ("pinch_middle", "pinch_middle"),
              ("two_fingers", "two_fingers"), ("open_palm", "open_palm"), ("fist", "fist"),
              ("pinky_up", "none"), ("relaxed", "none")],
    "volume": [("volume", "volume"), ("fist", "fist"), ("thumbs_up", "none")],
}
GAP, TRIM = 0.7, 1.0  # s without the hand that ends a pose; s dropped at each end of a pose while it forms


def segments(rows):
    segs, cur = [], []
    for r in rows:
        if cur and r["t"] - cur[-1]["t"] > GAP:
            segs.append(cur)
            cur = []
        cur.append(r)
    segs.append(cur)
    segs = [s for s in segs if s[-1]["t"] - s[0]["t"] > 3]  # brief flashes of the hand are not a pose
    return [[r for r in s if s[0]["t"] + TRIM <= r["t"] <= s[-1]["t"] - TRIM] for s in segs]


def main(path):
    rows = [json.loads(l) for l in open(path, encoding="utf-8") if l.strip()]
    s = Settings()
    current = pm.load("models/pose_model.joblib")
    X, y, groups = dataset.load("data/landmarks.csv")
    wizard = np.array([g.startswith("user-") for g in groups])
    clfs = {"current model": lambda lm: current.predict(lm)[0],
            "app (model, rules <0.8)": lambda lm: (lambda p, c: p if c >= s.pose_confidence else rules_classify(lm, s)[0])(*current.predict(lm)),
            "rules only": lambda lm: rules_classify(lm, s)[0]}
    for name, est in pm._models().items():
        est.fit(X[wizard], y[wizard])
        clfs[f"wizard-only {name}"] = (lambda e: lambda lm: str(e.predict(extract(lm)[None])[0]))(est)
    for role, order in ORDER.items():
        if "label" in rows[0]:  # tools/record_poses.py: labelled by the script, no gaps needed
            hand = "Right" if role == "mouse" else "Left"
            segs = [[r for r in rows if r["hand"] == hand and r["label"] == name] for name, _ in order]
        else:
            segs = segments([r for r in rows if r["role"] == role and "lm" in r])
        print(f"\n== {role}: {len(segs)} segments found, {len(order)} expected ==")
        if len(segs) != len(order):
            print("segment lengths (s):", [round(g[-1]["t"] - g[0]["t"], 1) for g in segs])
            continue
        head = f"{'pose':<14}{'n':>5}" + "".join(f"{k[:22]:>24}" for k in clfs)
        print(head)
        for (name, want), seg in zip(order, segs):
            if not seg:
                print(f"{name:<14}    0  (not recorded)")
                continue
            lms = [np.array(r["lm"]) for r in seg]
            cells = []
            for k, f in clfs.items():
                got = [r.get("pose", "n/a") for r in seg] if f is None else [f(lm) for lm in lms]
                top = Counter(got).most_common(1)[0][0]
                cells.append(f"{100 * np.mean([g == want for g in got]):5.0f}% (top {top[:8]})")
            extra = ""
            if name == "pinky_up":
                extra = f"  pinky_up() {100 * np.mean([pinky_up(m) for m in lms]):.0f}%"
            if name == "thumbs_up":
                extra = f"  thumbs_up() {100 * np.mean([thumbs_up(m) for m in lms]):.0f}%"
            print(f"{name:<14}{len(seg):>5}" + "".join(f"{c:>24}" for c in cells) + extra)


if __name__ == "__main__":
    main(sys.argv[1])
