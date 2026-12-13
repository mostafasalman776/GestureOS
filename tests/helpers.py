import numpy as np

# Hand pointing up, wrist at origin, palm size (0 -> 9) = 1, y grows downward like image coords.
MCP = {"index": (-0.35, -0.95), "middle": (0.0, -1.0), "ring": (0.25, -0.95), "pinky": (0.5, -0.85)}
FIRST = {"index": 5, "middle": 9, "ring": 13, "pinky": 17}


def _finger(lm, name, up):
    i, (x, y) = FIRST[name], MCP[name]
    lm[i] = (x, y, 0)
    lm[i + 1] = (x, y - 0.4, 0)
    if up:
        lm[i + 2], lm[i + 3] = (x, y - 0.7, 0), (x, y - 0.95, 0)
    else:  # folded back toward the palm
        lm[i + 2], lm[i + 3] = (x + 0.03, y - 0.05, 0), (x + 0.03, y + 0.1, 0)  # tip back below the knuckle, as MediaPipe sees a fist


def make_hand(pose):
    lm = np.zeros((21, 3))
    up = {"point": "i", "pinch_index": "imrp", "pinch_middle": "imrp", "two_fingers": "im",
          "open_palm": "imrp", "fist": "", "volume": "i", "none": "ip"}[pose]
    for k, n in zip("imrp", MCP):
        _finger(lm, n, k in up)
    if pose in ("open_palm", "volume"):
        lm[1:5] = [(-0.25, -0.15, 0), (-0.5, -0.35, 0), (-0.75, -0.45, 0), (-1.0, -0.55, 0)]
    else:  # tucked thumb
        lm[1:5] = [(-0.25, -0.15, 0), (-0.4, -0.35, 0), (-0.2, -0.5, 0), (-0.1, -0.35, 0)]
    if pose == "pinch_index":
        lm[4] = lm[8] + (0.05, 0, 0)
    if pose == "pinch_middle":
        lm[4] = lm[12] + (0.05, 0, 0)
    return lm


def noisy(pose, rng, sigma=0.02):
    lm = make_hand(pose)
    lm += rng.normal(0, sigma, lm.shape)
    lm[0] = 0
    return lm * rng.uniform(0.7, 1.4) + (rng.uniform(0.2, 0.6), rng.uniform(0.3, 0.7), 0)
