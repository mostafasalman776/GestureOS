import json
from dataclasses import asdict, dataclass, fields


@dataclass
class Settings:
    camera_index: int = 0
    mouse_hand: str = "Right"  # other hand = volume
    mirror: bool = True
    show_landmarks: bool = True
    detection_confidence: float = 0.7
    stable_frames: int = 3
    pose_confidence: float = 0.8
    smoothing: float = 0.35  # EMA alpha for cursor; higher = steadier and slower
    pinch_distance: float = 0.25  # tip distance / palm size that counts as touching (rules)
    drag_after: float = 0.4  # s
    double_click_window: float = 0.4  # s
    mouse_area: tuple = (0.55, 0.25, 0.95, 0.80)  # x0, y0, x1, y1 in frame coords
    volume_closed: float = 0.15
    volume_open: float = 1.10
    mute_hold: float = 1.0  # s


def load(path="settings.json") -> Settings:
    try:
        with open(path, encoding="utf-8") as f:
            d = json.load(f)
    except FileNotFoundError:
        return Settings()
    names = {f.name for f in fields(Settings)}
    d = {k: v for k, v in d.items() if k in names}
    if "mouse_area" in d:
        d["mouse_area"] = tuple(d["mouse_area"])  # JSON gives a list
    return Settings(**d)


def save(s: Settings, path="settings.json") -> None:
    with open(path, "w", encoding="utf-8") as f:
        json.dump(asdict(s), f, indent=2)
