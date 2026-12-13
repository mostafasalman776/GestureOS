import json
from dataclasses import asdict, dataclass, fields


@dataclass
class Settings:
    camera_index: int = 0
    mouse_hand: str = "Right"  # other hand = volume
    mirror: bool = True
    fast_camera: bool = False  # fixed exposure -6: 30 fps in dim light but too dark on this camera even in a lit room (2026-12-13)
    show_landmarks: bool = True
    detection_confidence: float = 0.7  # 0.5 read the face as a hand in a lit room; optical flow covers blur
    stable_frames: int = 2
    command_frames: int = 4  # frames to confirm pinch and two-finger poses
    smoothing: float = 0.35  # cursor steadiness (1 euro filter); higher = steadier and slower
    pinch_distance: float = 0.30  # tip distance / palm size that counts as touching (rules)
    pinch_release: float = 0.40  # tip distance / palm size above which a held pinch ends
    command_hold: float = 0.15  # s a pose must be held before right click / scroll
    command_cooldown: float = 0.35  # s without new discrete commands after a click or drag end
    arm_window: float = 0.5  # s a pinch may start after an index-up pose
    pointer_speed: float = 1.0  # cursor gain; doubled while the index is up
    drag_after: float = 0.8  # s; at 0.4 a normal 0.5-0.7 s pinch became a drag (trace 2026-12-13: 21 drags, most meant as clicks)
    double_click_window: float = 1.0  # s between two pinch clicks that make a double click
    mouse_area: tuple = (0.45, 0.25, 0.85, 0.65)  # x0, y0, x1, y1 in frame coords
    volume_closed: float = 0.15
    volume_open: float = 1.10
    mute_hold: float = 1.0  # s
    mini_pos: tuple = ()  # x, y of the mini camera; empty = bottom right


def load(path="settings.json") -> Settings:
    try:
        with open(path, encoding="utf-8") as f:
            d = json.load(f)
    except FileNotFoundError:
        return Settings()
    names = {f.name for f in fields(Settings)}
    d = {k: v for k, v in d.items() if k in names}
    for k in ("mouse_area", "mini_pos"):
        if k in d:
            d[k] = tuple(d[k])  # JSON gives a list
    return Settings(**d)


def save(s: Settings, path="settings.json") -> None:
    with open(path, "w", encoding="utf-8") as f:
        json.dump(asdict(s), f, indent=2)
