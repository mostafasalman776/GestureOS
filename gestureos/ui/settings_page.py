from dataclasses import replace

from PySide6.QtWidgets import (QCheckBox, QComboBox, QDoubleSpinBox, QHBoxLayout, QPushButton, QScrollArea,
                               QSpinBox, QVBoxLayout, QWidget)

from .. import paths, settings as settings_mod
from . import theme as T
from .widgets import Header, card, label

# (field, label, kind, extra)
GROUPS = [
    ("Camera and hands", [
        ("camera_index", "Camera index", "int", (0, 9)),
        ("mouse_hand", "Mouse hand", "combo", ("Right", "Left")),
        ("mirror", "Mirror image", "bool", None),
        ("fast_camera", "Fast camera (fixed exposure, darker image)", "bool", None),
        ("show_landmarks", "Show landmarks", "bool", None),
        ("detection_confidence", "Detection confidence", "float", (0.1, 0.99, 0.05)),
    ]),
    ("Safety", [
        ("stable_frames", "Stable frames", "int", (1, 15)),
        ("command_frames", "Command frames", "int", (1, 15)),
    ]),
    ("Mouse", [
        ("smoothing", "Smoothing", "float", (0.0, 0.95, 0.05)),
        ("pinch_distance", "Pinch distance", "float", (0.05, 1.0, 0.01)),
        ("pinch_release", "Pinch release distance", "float", (0.1, 1.5, 0.01)),
        ("command_hold", "Command hold (s)", "float", (0.0, 1.0, 0.05)),
        ("command_cooldown", "Command cooldown (s)", "float", (0.0, 1.5, 0.05)),
        ("arm_window", "Arm window (s)", "float", (0.1, 2.0, 0.05)),
        ("pointer_speed", "Pointer speed", "float", (0.2, 3.0, 0.1)),
        ("drag_after", "Drag after (s)", "float", (0.1, 2.0, 0.05)),
        ("double_click_window", "Double click window (s)", "float", (0.1, 1.5, 0.05)),
        ("mouse_area", "Mouse area (x0 y0 x1 y1)", "area", None),
    ]),
    ("Volume", [
        ("volume_closed", "Closed distance", "float", (0.0, 1.0, 0.01)),
        ("volume_open", "Open distance", "float", (0.2, 3.0, 0.05)),
        ("mute_hold", "Mute hold (s)", "float", (0.3, 3.0, 0.1)),
    ]),
]


def _dspin(lo, hi, step):
    w = QDoubleSpinBox()
    w.setRange(lo, hi)
    w.setSingleStep(step)
    w.setDecimals(2)
    w.setButtonSymbols(QDoubleSpinBox.NoButtons)
    return w


class SettingsPage(QWidget):
    def __init__(self, win):
        super().__init__()
        self.win = win
        self.w = {}
        self.status = label("", 12, T.TEXT3)
        save = QPushButton("Save")
        save.setObjectName("primary")
        save.clicked.connect(self.save)
        inner = QWidget()
        il = QVBoxLayout(inner)
        il.setContentsMargins(0, 0, 8, 0)
        il.setSpacing(16)
        for title, rows in GROUPS:
            c, l = card(title)
            for f, name, kind, ex in rows:
                row = QHBoxLayout()
                row.addWidget(label(name, 13, T.TEXT))
                row.addStretch()
                if kind == "int":
                    w = QSpinBox()
                    w.setRange(*ex)
                elif kind == "float":
                    w = _dspin(*ex)
                elif kind == "combo":
                    w = QComboBox()
                    w.addItems(ex)
                elif kind == "bool":
                    w = QCheckBox()
                else:
                    w = [_dspin(0, 1, 0.05) for _ in range(4)]
                self.w[f] = w
                for x in (w if kind == "area" else [w]):
                    if kind != "bool":
                        x.setFixedWidth(72 if kind == "area" else 120)
                    row.addWidget(x)
                l.addLayout(row)
            il.addWidget(c)
        il.addStretch()
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setWidget(inner)
        lay = QVBoxLayout(self)
        lay.setContentsMargins(32, 28, 32, 28)
        lay.setSpacing(20)
        lay.addWidget(Header("Settings", "", save))
        lay.addWidget(scroll, 1)
        lay.addWidget(self.status)
        self.load_values()

    def load_values(self):
        s = self.win.settings
        for f, w in self.w.items():
            v = getattr(s, f)
            if isinstance(w, list):
                for x, val in zip(w, v):
                    x.setValue(val)
            elif isinstance(w, QCheckBox):
                w.setChecked(bool(v))
            elif isinstance(w, QComboBox):
                w.setCurrentText(v)
            else:
                w.setValue(v)

    def save(self):
        vals = {}
        for f, w in self.w.items():
            if isinstance(w, list):
                vals[f] = tuple(round(x.value(), 2) for x in w)
            elif isinstance(w, QCheckBox):
                vals[f] = w.isChecked()
            elif isinstance(w, QComboBox):
                vals[f] = w.currentText()
            else:
                vals[f] = w.value()
        x0, y0, x1, y1 = vals["mouse_area"]
        if x1 <= x0 or y1 <= y0:
            self.status.setText("Mouse area needs x1 > x0 and y1 > y0.")
            return
        s = replace(self.win.settings, **vals)
        try:
            settings_mod.save(s, str(paths.SETTINGS))
        except Exception as e:
            self.status.setText(f"Could not write settings.json. {e}")
            return
        self.win.apply_settings(s)
        self.status.setText("Saved and applied.")
