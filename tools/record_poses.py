"""Guided recording for tools/eval_trace.py: the window names each pose, so every frame carries its true label.

Close GestureOS first (it holds the camera). Usage: python tools/record_poses.py out.jsonl [pose ...]   (poses given: only those, appended)
Each pose: 3 s to get ready (not recorded), then 10 s recorded. Esc quits early.
"""
import json
import sys
import time
from pathlib import Path

import cv2

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from gestureos import paths, settings as settings_mod  # noqa: E402
from gestureos.tracker import HandTracker  # noqa: E402

SCRIPT = [("Right", p) for p in ("point", "pinch_index", "pinch_middle", "two_fingers", "open_palm", "fist",
                                 "pinky_up", "relaxed")] + [("Left", p) for p in ("volume", "fist", "thumbs_up")]
READY, HOLD = 3.0, 10.0


def main(out):
    s = settings_mod.load(str(paths.SETTINGS))
    tracker = HandTracker(s)
    tracker.swap_labels = s.mirror  # same as the worker
    cap = cv2.VideoCapture(s.camera_index, cv2.CAP_DSHOW)
    only = sys.argv[2:]  # pose names to record again, appended to out
    with open(out, "a" if only else "w", buffering=1, encoding="utf-8") as f:
        # a name outside SCRIPT (a letter, e.g. N) is recorded on the right hand: draw it again and again
        extra = [("Right", n) for n in only if n not in {p for _, p in SCRIPT}]
        for hand, pose in [p for p in SCRIPT if not only or p[1] in only] + extra:
            start = time.monotonic()
            while (el := time.monotonic() - start) < READY + HOLD:
                ok, bgr = cap.read()
                if not ok:
                    continue
                if s.mirror:
                    bgr = cv2.flip(bgr, 1)
                hands = tracker.process(bgr)
                rec = el >= READY
                for h in hands:
                    if rec and h.label == hand:
                        f.write(json.dumps(dict(t=round(time.monotonic(), 3), hand=hand, label=pose,
                                                lm=h.lm.round(4).tolist())) + "\n")
                txt = f"{hand} hand: {pose}  " + (f"REC {READY + HOLD - el:4.1f}s" if rec else f"get ready {READY - el:3.1f}")
                cv2.rectangle(bgr, (0, 0), (bgr.shape[1], 40), (0, 0, 200) if rec else (60, 60, 60), -1)
                cv2.putText(bgr, txt, (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
                cv2.imshow("GestureOS pose recording", bgr)
                cv2.setWindowProperty("GestureOS pose recording", cv2.WND_PROP_TOPMOST, 1)  # it opened behind other windows
                if cv2.waitKey(1) == 27:
                    return
    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main(sys.argv[1])
