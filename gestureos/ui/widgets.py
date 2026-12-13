from PySide6.QtCore import QRectF, Qt, Signal
from PySide6.QtGui import QColor, QFontMetrics, QImage, QPainter, QPainterPath, QPen, QPixmap
from PySide6.QtWidgets import (QFrame, QHBoxLayout, QLabel, QPushButton, QSizePolicy, QVBoxLayout,
                               QWidget)

from . import theme as T

POSE_LABEL = {"point": "Move", "pinch_index": "Click / drag", "pinch_middle": "Right click",
              "two_fingers": "Scroll", "open_palm": "Paused", "fist": "Fist", "volume": "Volume",
              "none": "No pose"}
POSE_SHORT = {"point": "point", "pinch_index": "pinch idx", "pinch_middle": "pinch mid",
              "two_fingers": "2 fingers", "open_palm": "palm", "fist": "fist", "volume": "volume",
              "none": "none"}


def label(text="", size=13, color=T.TEXT, weight=400, mono=False, wrap=False) -> QLabel:
    l = QLabel(text)
    l.setFont(T.font(size, weight, mono))
    l.setStyleSheet(f"color:{color};")
    l.setWordWrap(wrap)
    return l


def card(title=None) -> tuple[QFrame, QVBoxLayout]:
    f = QFrame()
    f.setObjectName("card")
    lay = QVBoxLayout(f)
    lay.setContentsMargins(16, 14, 16, 14)
    lay.setSpacing(8)
    if title:
        lay.addWidget(label(title, 12, T.TEXT3))
    return f, lay


class Header(QWidget):
    def __init__(self, title, suffix="", right: QWidget | None = None):
        super().__init__()
        self.setSizePolicy(QSizePolicy.Preferred, QSizePolicy.Fixed)
        lay = QHBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        self.title = QLabel()
        self.title.setFont(T.font(28, 500))
        self.title.setTextFormat(Qt.RichText)
        self._t = title
        self.set_suffix(suffix)
        lay.addWidget(self.title)
        lay.addStretch()
        if right:
            lay.addWidget(right)

    def set_suffix(self, suffix):
        self.title.setText(f"{self._t} <span style='color:{T.TEXT3}'>{suffix}</span>" if suffix else self._t)


class Bar(QWidget):
    def __init__(self, color=T.TEXT, height=4):
        super().__init__()
        self.color, self.value = color, 0.0
        self.setFixedHeight(height)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)

    def set_value(self, v):
        self.value = max(0.0, min(1.0, v))
        self.update()

    def paintEvent(self, _):
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        r = QRectF(self.rect())
        p.setPen(Qt.NoPen)
        p.setBrush(QColor(T.RAISED))
        p.drawRoundedRect(r, r.height() / 2, r.height() / 2)
        p.setBrush(QColor(self.color))
        p.drawRoundedRect(QRectF(0, 0, r.width() * self.value, r.height()), r.height() / 2, r.height() / 2)


class CameraView(QWidget):
    """4:3 rounded view (the camera's own shape, so nothing is cropped), as large as fits: frame, overlays
    (legend, fps, chips) or a message state."""
    button_clicked = Signal()
    box_height = Signal(int)  # so a side column can end where the picture ends

    def __init__(self):
        super().__init__()
        self._pix = None
        self._stats = ""
        self._chip = None       # (text, color) top-left
        self._note = ""         # bottom-centre
        self._msg = None
        self._legend = True
        self.btn = QPushButton(self)
        self.btn.setObjectName("primary")
        self.btn.clicked.connect(self.button_clicked)
        self.btn.hide()
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        self.setMinimumSize(320, 240)

    def sizeHint(self):
        from PySide6.QtCore import QSize
        return QSize(640, 480)

    def _box(self):
        w = min(self.width(), self.height() * 4 / 3)
        return QRectF((self.width() - w) / 2, 0, w, w * 3 / 4)

    def set_frame(self, img: QImage):
        if self._msg:
            return
        self._pix = QPixmap.fromImage(img)
        self.update()

    def set_stats(self, text):
        self._stats = text
        self.update()

    def set_chip(self, text, color=T.ERR):
        self._chip = (text, color) if text else None
        self.update()

    def set_note(self, text):
        self._note = text
        self.update()

    def set_message(self, title, body, button=None):
        self._msg = (title, body)
        self.btn.setText(button or "")
        self.btn.setVisible(bool(button))
        self._place()
        self.update()

    def clear_message(self):
        if self._msg:
            self._msg = None
            self.btn.hide()
            self.update()

    def resizeEvent(self, e):
        self._place()
        self.setMaximumHeight(max(240, self.width() * 3 // 4))  # never taller than the picture, so text below follows it
        self.box_height.emit(int(self._box().height()))

    def _place(self):
        self.btn.adjustSize()
        b = self._box()
        self.btn.move(int(b.center().x() - self.btn.width() / 2), int(b.center().y() + 28))

    def _chip_draw(self, p, parts, x, y, right=False):
        """parts: list of (color|None, text). Draws a dark pill; returns nothing."""
        p.setFont(T.font(11, 400, True))
        fm = QFontMetrics(p.font())
        w = sum(fm.horizontalAdvance(t) + 10 + (16 if c else 0) for c, t in parts) + 10
        h = 24
        if right:
            x -= w
        p.setPen(Qt.NoPen)
        p.setBrush(QColor(15, 15, 16, 200))
        p.drawRoundedRect(QRectF(x, y, w, h), 6, 6)
        cx = x + 10
        for c, t in parts:
            if c:
                p.setBrush(QColor(c))
                p.drawEllipse(QRectF(cx, y + h / 2 - 3.5, 7, 7))
                cx += 16
            p.setPen(QColor(T.TEXT2))
            p.drawText(QRectF(cx, y, fm.horizontalAdvance(t) + 2, h), Qt.AlignVCenter, t)
            cx += fm.horizontalAdvance(t) + 10

    def paintEvent(self, _):
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        p.setRenderHint(QPainter.SmoothPixmapTransform)
        b = self._box()
        p.translate(b.topLeft())
        r = QRectF(0, 0, b.width(), b.height())
        path = QPainterPath()
        path.addRoundedRect(r, 14, 14)
        p.setClipPath(path)
        p.fillRect(r, QColor(T.CARD))
        if self._msg:
            p.setPen(QColor(T.TEXT))
            p.setFont(T.font(16, 500))
            p.drawText(QRectF(0, r.height() / 2 - 56, r.width(), 28), Qt.AlignCenter, self._msg[0])
            p.setPen(QColor(T.TEXT2))
            p.setFont(T.font(13))
            p.drawText(QRectF(40, r.height() / 2 - 24, r.width() - 80, 48),
                       Qt.AlignHCenter | Qt.AlignTop | Qt.TextWordWrap, self._msg[1])
        elif self._pix:
            p.drawPixmap(r, self._pix, QRectF(self._pix.rect()))
        else:
            p.setPen(QColor(T.TEXT3))
            p.setFont(T.font(13))
            p.drawText(r, Qt.AlignCenter, "Starting camera")
        if not self._msg:
            if self._chip:
                self._chip_draw(p, [(self._chip[1], self._chip[0])], 12, 12)
            if self._stats:
                self._chip_draw(p, [(None, self._stats)], r.width() - 12, 12, right=True)
            if self._legend:
                self._chip_draw(p, [(c, n) for n, c in T.FINGERS], 12, r.height() - 36)
            if self._note:
                p.setFont(T.font(12))
                w = QFontMetrics(p.font()).horizontalAdvance(self._note) + 28
                p.setPen(Qt.NoPen)
                p.setBrush(QColor(15, 15, 16, 220))
                box = QRectF((r.width() - w) / 2, r.height() / 2 - 15, w, 30)
                p.drawRoundedRect(box, 8, 8)
                p.setPen(QColor(T.TEXT))
                p.drawText(box, Qt.AlignCenter, self._note)
        p.setClipping(False)
        p.setPen(QPen(QColor(237, 237, 237, 20), 1))
        p.setBrush(Qt.NoBrush)
        p.drawRoundedRect(r.adjusted(0.5, 0.5, -0.5, -0.5), 14, 14)
