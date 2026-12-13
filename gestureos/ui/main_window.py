import time
from dataclasses import replace

from PySide6.QtCore import QEvent, QRectF, QTimer, Qt
from PySide6.QtGui import QColor, QKeySequence, QPainter, QShortcut
from PySide6.QtWidgets import (QButtonGroup, QHBoxLayout, QMainWindow, QPushButton, QStackedWidget,
                               QVBoxLayout, QWidget)

from .. import paths, settings as settings_mod
from ..worker import Worker
from . import theme as T
from .alert import Alert
from .collect import CollectPage
from .live import LivePage
from .mini import MiniCamera
from .settings_page import SettingsPage
from .setup import SetupPage
from .train import TrainPage
from .widgets import label


class Glyph(QWidget):
    """Small hand mark: four fingers and a thumb."""
    def __init__(self):
        super().__init__()
        self.setFixedSize(20, 20)

    def paintEvent(self, _):
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        p.setPen(Qt.NoPen)
        p.setBrush(QColor(T.TEXT))
        for x, h in ((4, 9), (8, 12), (12, 11), (16, 8)):
            p.drawRoundedRect(QRectF(x - 1.5, 17 - h - 3, 3, h), 1.5, 1.5)
        p.drawRoundedRect(QRectF(3, 12, 14, 6), 3, 3)


class MainWindow(QMainWindow):
    def __init__(self, settings, dry=False):
        super().__init__()
        self.settings = settings
        self.model_name = "rules only"
        self.setWindowTitle("GestureOS")
        self.resize(1280, 800)
        self.setMinimumSize(1100, 700)
        self.worker = Worker(settings, dry=dry)
        self.pages = [LivePage(self), CollectPage(self), TrainPage(self), SettingsPage(self)]
        self.stack = QStackedWidget()
        for p in self.pages:
            self.stack.addWidget(p)

        root = QWidget()
        root.setObjectName("root")
        lay = QHBoxLayout(root)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(0)
        lay.addWidget(self._sidebar())
        lay.addWidget(self.stack, 1)
        self.setup = SetupPage(self)
        self.setup.finished.connect(self.end_setup)
        self.top = QStackedWidget()
        self.top.addWidget(root)
        self.top.addWidget(self.setup)
        self.setCentralWidget(self.top)

        w = self.worker
        self.mini = MiniCamera(self)
        w.frame.connect(self._on_frame)
        w.frame.connect(self.mini.on_frame)
        w.status.connect(self.mini.on_status)
        w.status.connect(self._on_status)
        w.error.connect(self._on_error)
        w.recorded.connect(lambda *a: self._page().on_recorded(*a) if hasattr(self._page(), 'on_recorded') else None)
        w.action_logged.connect(self.pages[0].on_log)
        w.action_logged.connect(self._on_action)
        self.alert, self._hand_t, self._hand_warned, self._edge = Alert(), None, False, None
        for key, fn in (("Space", self.toggle_control), ("L", self.toggle_landmarks), ("H", self.swap_hands)):
            QShortcut(QKeySequence(key), self, activated=fn)
        if paths.MODEL_NAME.exists() and paths.MODEL.exists():
            self.model_name = paths.MODEL_NAME.read_text().strip() or "trained model"
        elif paths.MODEL.exists():
            self.model_name = "trained model"
        self._refresh_foot()
        self.goto(0)
        if not paths.SETUP_DONE.exists():
            self.begin_setup()

    def _page(self):
        return self.setup if self.top.currentIndex() == 1 else self.stack.currentWidget()

    def begin_setup(self):
        # control stays off until the wizard is done, so the hand only records
        self.worker.control_on = False
        self.top.setCurrentIndex(1)
        self.setup.begin()

    def end_setup(self):
        self.top.setCurrentIndex(0)
        self.worker.control_on = True
        self.goto(0)

    def _sidebar(self):
        sb = QWidget()
        sb.setObjectName("sidebar")
        sb.setFixedWidth(248)
        l = QVBoxLayout(sb)
        l.setContentsMargins(16, 20, 16, 16)
        l.setSpacing(2)
        logo = QHBoxLayout()
        logo.setContentsMargins(8, 0, 0, 0)
        logo.addWidget(Glyph())
        logo.addWidget(label("GestureOS", 15, T.TEXT, 500))
        logo.addStretch()
        l.addLayout(logo)
        l.addSpacing(20)
        self.nav = QButtonGroup(self)
        for i, name in enumerate(("Live", "Collect data", "Train and evaluate", "Settings")):
            b = QPushButton(name)
            b.setObjectName("nav")
            b.setCheckable(True)
            self.nav.addButton(b, i)
            l.addWidget(b)
        self.nav.idClicked.connect(self.goto)
        l.addSpacing(24)
        head = label("Shortcuts", 11, T.TEXT3)
        head.setContentsMargins(12, 0, 0, 0)
        l.addWidget(head)
        l.addSpacing(6)
        for key, text in (("Space", "Pause control"), ("L", "Show landmarks"), ("H", "Swap hands")):
            row = QHBoxLayout()
            row.setContentsMargins(12, 0, 0, 0)
            row.setSpacing(8)
            k = label(key)
            k.setObjectName("keycap")
            k.setFixedWidth(48)  # same width for every key, so the texts line up
            k.setAlignment(Qt.AlignCenter)
            k.setFont(T.font(11, 400, True))
            row.addWidget(k)
            row.addWidget(label(text, 12, T.TEXT2))
            row.addStretch()
            l.addLayout(row)
            l.addSpacing(4)
        l.addStretch()
        self.cam_lbl = label("", 11, T.TEXT3, mono=True)
        self.model_lbl = label("", 11, T.TEXT3, mono=True)
        for w in (self.cam_lbl, self.model_lbl):
            w.setContentsMargins(12, 0, 0, 0)
            l.addWidget(w)
        self.cam = (self.settings.camera_index, None)
        return sb

    def _refresh_foot(self):
        idx, res = self.cam
        self.cam_lbl.setText(f"camera {idx}" + (f" · {res[0]}×{res[1]}" if res else ""))
        self.model_lbl.setText(f"model: {self.model_name}")

    def set_model_name(self, name):
        self.model_name = name
        self._refresh_foot()

    def goto(self, i):
        self.stack.setCurrentIndex(i)
        self.nav.button(i).setChecked(True)
        if i == 1:
            self.pages[1].refresh()
        elif i == 2:
            self.pages[2].refresh()
        elif i == 3:
            self.pages[3].load_values()

    def _on_frame(self, img):
        page = self._page()
        if hasattr(page, "on_frame"):
            page.on_frame(img)

    def _on_status(self, st):
        self._watch_hand(st)
        self.cam = (st["cam"], st["res"])
        if st["model"] == "rules":
            self.model_name = "rules only"
        elif self.model_name == "rules only":
            self.model_name = "trained model"
        self._refresh_foot()
        page = self._page()
        if hasattr(page, "on_status"):
            page.on_status(st)

    def _watch_hand(self, st, lost_after=1.0):
        # warn once when the mouse hand has been out of the camera for a second while control is on
        now = time.monotonic()
        edge = st["mouse"]["edge"] if st["mouse"] and st["control_on"] and not st["collecting"] else None
        if edge and edge != self._edge:
            self.alert.show_message(f"Hand near the {edge} edge of the camera", warn=True, ms=1500)
        self._edge = edge
        if st["mouse"] is not None:
            if self._hand_warned:
                self.alert.show_message("Hand is back", ms=1200)
            self._hand_t, self._hand_warned = now, False
        elif (self._hand_t is not None and not self._hand_warned and st["control_on"] and not st["collecting"]
              and now - self._hand_t > lost_after):
            self._hand_warned = True
            self.alert.show_message("Your hand left the camera", warn=True, ms=4000)

    def _on_action(self, name):
        if name in ("Muted", "Unmuted", "Play / pause", "Forward", "Back") or name.startswith(("Opening", "Closing", "Minimizing", "Letter")):
            self.alert.show_message(name, warn=name in ("Muted", "Letter not clear, draw it bigger"))

    def changeEvent(self, e):
        if e.type() in (QEvent.WindowStateChange, QEvent.ActivationChange):
            QTimer.singleShot(0, self._place_mini)  # state settles after the event
        super().changeEvent(e)

    def _place_mini(self):
        if self.isActiveWindow() and not self.isMinimized():
            self.mini.closed = False
            self.mini.hide()
        elif not self.mini.closed and self.top.currentIndex() == 0:
            self.mini.show()

    def _on_error(self, msg):
        for p in self.pages[:2] + [self.setup]:
            p.on_error(msg)

    def toggle_control(self):
        if self.top.currentIndex() == 1:
            return
        self.worker.control_on = not self.worker.control_on

    def toggle_landmarks(self):
        self.worker.show_landmarks = not self.worker.show_landmarks

    def swap_hands(self):
        s = replace(self.settings, mouse_hand="Left" if self.settings.mouse_hand == "Right" else "Right")
        self.apply_settings(s)

    def apply_settings(self, s):
        self.settings = s
        self.worker.set_settings(s)
        self.pages[0].refresh_titles()
        self.pages[3].load_values()

    def closeEvent(self, e):
        self.mini.close()
        self.worker.stop()
        super().closeEvent(e)
