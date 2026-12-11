"""Always-on-top toast at the top of the screen, seen even while another app has focus."""
from PySide6.QtCore import Qt, QTimer
from PySide6.QtGui import QGuiApplication
from PySide6.QtWidgets import QLabel

from . import theme as T

try:
    import winsound
except ImportError:  # not Windows: no sound, the toast still shows
    winsound = None


class Alert(QLabel):
    def __init__(self):
        super().__init__(None, Qt.Tool | Qt.FramelessWindowHint | Qt.WindowStaysOnTopHint
                         | Qt.WindowDoesNotAcceptFocus | Qt.WindowTransparentForInput)
        self.setAttribute(Qt.WA_ShowWithoutActivating)
        self.setAlignment(Qt.AlignCenter)
        self._timer = QTimer(self, singleShot=True, timeout=self.hide)

    def show_message(self, text, warn=False, ms=2500):
        dot = T.ERR if warn else T.POS
        self.setText(f'<span style="color:{dot}">●</span>&nbsp;&nbsp;{text}')
        self.setStyleSheet(f"QLabel{{background:{T.RAISED};color:{T.TEXT};border:1px solid {T.HAIR};"
                           f"border-radius:12px;padding:12px 20px;font-family:'{T.UI_FONT}';font-size:15px;}}")
        self.adjustSize()
        geo = QGuiApplication.primaryScreen().availableGeometry()
        self.move(geo.center().x() - self.width() // 2, geo.top() + 24)
        self.show()
        if winsound:
            winsound.MessageBeep(winsound.MB_ICONEXCLAMATION if warn else winsound.MB_OK)
        self._timer.start(ms)
