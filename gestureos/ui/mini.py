from dataclasses import replace

from PySide6.QtCore import Qt
from PySide6.QtGui import QGuiApplication, QPixmap
from PySide6.QtWidgets import QHBoxLayout, QLabel, QPushButton, QVBoxLayout, QWidget

from .. import paths, settings as settings_mod
from . import theme as T
from .widgets import POSE_LABEL, label

W, H, BAR, FOOT = 240, 180, 22, 24


class MiniCamera(QWidget):
    """Small always-on-top camera shown while the main window is minimized or behind another app."""

    def __init__(self, win):
        # Tool + no focus: clicking it never steals the keyboard from the video player
        super().__init__(None, Qt.Tool | Qt.FramelessWindowHint | Qt.WindowStaysOnTopHint
                         | Qt.WindowDoesNotAcceptFocus)
        self.setAttribute(Qt.WA_ShowWithoutActivating)
        self.win, self.closed, self._grab = win, False, None
        self.setFixedSize(W, BAR + H + FOOT)
        self.setStyleSheet(f"background: {T.CARD};")
        bar = QHBoxLayout()
        bar.setContentsMargins(8, 0, 2, 0)
        bar.addWidget(label("GestureOS", 11, T.TEXT2))
        bar.addStretch()
        x = QPushButton("×")
        x.setFixedSize(20, 20)
        x.setFocusPolicy(Qt.NoFocus)
        x.setStyleSheet(f"QPushButton {{ color: {T.TEXT3}; background: transparent; border: none; font-size: 14px; }}"
                        f"QPushButton:hover {{ color: {T.TEXT}; }}")
        x.clicked.connect(self.close_until_next)
        bar.addWidget(x)
        top = QWidget()
        top.setFixedHeight(BAR)
        top.setLayout(bar)
        self.view = QLabel()
        self.view.setFixedSize(W, H)
        self.view.setAlignment(Qt.AlignCenter)
        self.view.setStyleSheet("background: #000;")
        foot = QHBoxLayout()
        foot.setContentsMargins(8, 0, 8, 0)
        self.state = label("", 11, T.TEXT3)
        self.fps = label("", 11, T.TEXT3, mono=True)
        foot.addWidget(self.state)
        foot.addStretch()
        foot.addWidget(self.fps)
        bottom = QWidget()
        bottom.setFixedHeight(FOOT)
        bottom.setLayout(foot)
        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(0)
        for w in (top, self.view, bottom):
            lay.addWidget(w)
        pos = tuple(win.settings.mini_pos or ())
        if len(pos) == 2:
            self.move(*pos)
        else:
            r = QGuiApplication.primaryScreen().availableGeometry()
            self.move(r.right() - self.width() - 16, r.bottom() - self.height() - 16)

    def on_frame(self, img):
        if self.isVisible():
            self.view.setPixmap(QPixmap.fromImage(img).scaled(W, H, Qt.KeepAspectRatio, Qt.SmoothTransformation))

    def on_status(self, st):
        if not self.isVisible():
            return
        m = st["mouse"]
        text, color = (("Paused · open palm", T.HILITE) if st["paused"] else
                       ("Drawing a letter", T.PINKY) if st.get("drawing") else
                       ("No hand in view", T.TEXT3) if st["n_hands"] == 0 else
                       (f"Mouse · {POSE_LABEL.get(m['pose'], m['pose']).lower()}" if m else "Volume hand", T.TEXT))
        self.state.setText(text)
        self.state.setStyleSheet(f"color: {color};")
        self.fps.setText(f"{st['fps']:.0f} fps")
        self.fps.setStyleSheet(f"color: {T.POS if st['fps'] >= 20 else T.HILITE};")

    def close_until_next(self):
        self.closed = True
        self.hide()

    def mousePressEvent(self, e):
        if e.button() == Qt.LeftButton:
            self._grab = e.globalPosition().toPoint() - self.pos()

    def mouseMoveEvent(self, e):
        if self._grab is not None:
            self.move(e.globalPosition().toPoint() - self._grab)

    def mouseReleaseEvent(self, e):
        if self._grab is None:
            return
        self._grab = None
        self.win.settings = replace(self.win.settings, mini_pos=(self.x(), self.y()))
        try:
            settings_mod.save(self.win.settings, str(paths.SETTINGS))
        except OSError:
            pass  # place is a nicety; losing it is not worth an error
