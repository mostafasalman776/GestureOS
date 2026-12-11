"""Pose drawings shared by the setup wizard (same art as docs/gestures.png)."""
from PySide6.QtCore import QPointF, QRectF, Qt
from PySide6.QtGui import QColor, QPainter, QPainterPath, QPen
from PySide6.QtWidgets import QWidget

from . import theme as T

SKIN, ACC, THUMB, RED = "#4a4a4f", "#5fc7f0", "#f5b84a", "#e5484d"

base = {"i": (48, 88), "m": (64, 86), "r": (80, 88), "p": (94, 92)}
up = {"i": (48, 30), "m": (64, 24), "r": (80, 30), "p": (94, 44)}


def stroke(p, pts, col, w=13):
    p.setPen(QPen(QColor(col), w, Qt.SolidLine, Qt.RoundCap, Qt.RoundJoin))
    path = QPainterPath(QPointF(*pts[0]))
    if len(pts) == 3:
        path.quadTo(QPointF(*pts[1]), QPointF(*pts[2]))
    else:
        for q in pts[1:]:
            path.lineTo(QPointF(*q))
    p.drawPath(path)


def finger(p, k, state, col=SKIN):
    b = base[k]
    if state == "up":
        stroke(p, [b, up[k]], col)
    elif state == "down":
        stroke(p, [b, (b[0], b[1] - 14)], col)
    else:
        mid, tip = state
        stroke(p, [b, mid], col)
        stroke(p, [mid, (mid[0] - 2, mid[1] - 8), tip], col)


def thumb(p, tip, col=SKIN, dashed=False):
    if dashed:
        p.setOpacity(0.35)
    stroke(p, [(42, 128), tip], col)
    p.setOpacity(1)


def palm(p):
    p.setPen(Qt.NoPen)
    p.setBrush(QColor(SKIN))
    p.drawRoundedRect(QRectF(38, 82, 66, 68), 18, 18)
    p.drawRoundedRect(QRectF(50, 146, 42, 20), 4, 4)


def dot(p, x, y):
    p.setPen(Qt.NoPen)
    p.setBrush(QColor(RED))
    p.drawEllipse(QPointF(x, y), 6, 6)


def arrow(p, x, y1, y2):
    p.setPen(QPen(QColor(RED), 2.5, Qt.SolidLine, Qt.RoundCap))
    p.drawLine(QPointF(x, y1), QPointF(x, y2))
    for d in (-1, 1):
        for yy, s in ((y1, 1), (y2, -1)):
            p.drawLine(QPointF(x, yy), QPointF(x + 6 * d, yy + 7 * s))


def hand_point(p, t=False):
    thumb(p, (62, 112)); palm(p); finger(p, "i", "up", ACC)
    for k in "mrp": finger(p, k, "down")


def hand_pinch(p):
    palm(p); finger(p, "i", ((44, 56), (28, 60)), ACC); thumb(p, (28, 66), THUMB)
    for k in "mrp": finger(p, k, "down")
    dot(p, 28, 62)


def hand_drag(p):
    hand_pinch(p)
    p.setPen(QPen(QColor(RED), 2.5, Qt.DashLine, Qt.RoundCap))
    p.drawLine(QPointF(108, 60), QPointF(134, 60))
    p.drawLine(QPointF(134, 60), QPointF(127, 54)); p.drawLine(QPointF(134, 60), QPointF(127, 66))


def hand_right(p):
    palm(p); finger(p, "i", "up"); finger(p, "m", ((64, 58), (54, 62)), ACC); thumb(p, (54, 70), THUMB)
    for k in "rp": finger(p, k, "down")
    dot(p, 54, 66)


def hand_scroll(p):
    thumb(p, (62, 112)); palm(p)
    stroke(p, [(48, 88), (44, 30)], ACC); stroke(p, [(64, 86), (66, 24)], ACC)
    for k in "rp": finger(p, k, "down")
    arrow(p, 122, 20, 80)


def hand_palm(p):
    thumb(p, (12, 94), THUMB); palm(p)
    for k in "imrp": finger(p, k, "up", ACC)


def hand_volume(p):
    thumb(p, (12, 100), THUMB); palm(p); finger(p, "i", "up", ACC)
    for k in "mrp": finger(p, k, "down")
    p.setPen(QPen(QColor(RED), 2, Qt.DashLine)); p.setBrush(Qt.NoBrush)
    path = QPainterPath(QPointF(20, 80)); path.quadTo(QPointF(26, 50), QPointF(44, 42)); p.drawPath(path)


def hand_fist(p):
    palm(p)
    for k in "imrp": finger(p, k, "down")
    thumb(p, (70, 104), THUMB)




def hand_none(p):
    # relaxed hand: every finger half bent, nothing pointing
    thumb(p, (30, 100)); palm(p)
    finger(p, "i", ((44, 58), (34, 66))); finger(p, "m", ((62, 54), (52, 62)))
    finger(p, "r", ((80, 58), (72, 66))); finger(p, "p", ((96, 68), (90, 76)))


ART = {"point": hand_point, "pinch_index": hand_pinch, "pinch_middle": hand_right, "two_fingers": hand_scroll,
       "open_palm": hand_palm, "fist": hand_fist, "volume": hand_volume, "none": hand_none}


class PoseArt(QWidget):
    """Draws one pose; the left hand is the mirrored right-hand drawing."""

    def __init__(self):
        super().__init__()
        self.pose, self.left = "point", False
        self.setMinimumSize(220, 220)

    def set_pose(self, pose, left):
        self.pose, self.left = pose, left
        self.update()

    def paintEvent(self, _):
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        k = min(self.width(), self.height()) / 180
        p.translate((self.width() - 180 * k) / 2, (self.height() - 180 * k) / 2)
        p.scale(k, k)
        p.translate(22, 4)
        if self.left:
            p.translate(140, 0)
            p.scale(-1, 1)
        ART[self.pose](p)
