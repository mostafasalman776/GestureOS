import joblib
import numpy as np
from PySide6.QtCore import QRectF, Qt, QThread, Signal
from PySide6.QtGui import QColor, QPainter
from PySide6.QtWidgets import (QAbstractItemView, QHBoxLayout, QPushButton, QStackedWidget, QTableWidget,
                               QTableWidgetItem, QVBoxLayout, QWidget)

from .. import dataset, model, paths
from ..poses import POSES
from . import theme as T
from .widgets import POSE_SHORT, Header, card, label


def pct(v):
    v = float(v)
    return v * 100 if v <= 1.0 else v


class TrainJob(QThread):
    done = Signal(dict)
    failed = Signal(str)

    def run(self):
        try:
            X, y, g = dataset.load(str(paths.DATA))
            results = model.compare(X, y, g)
            joblib.dump(results, paths.RESULTS)
            self.done.emit(results)
        except Exception as e:
            self.failed.emit(f"{type(e).__name__}: {e}")


def load_results():
    try:
        return joblib.load(paths.RESULTS) if paths.RESULTS.exists() else {}
    except Exception:
        return {}


def use_model(win, name, result):
    """Make one trained model (or the rules, estimator None) the one the live view uses."""
    if result.estimator is None:
        paths.MODEL.unlink(missing_ok=True)
        paths.MODEL_NAME.unlink(missing_ok=True)
        name = "rules only"
    else:
        model.save(result.estimator, str(paths.MODEL))
        paths.MODEL_NAME.write_text(name)
    win.worker.reload_model()
    win.set_model_name(name)
    return name


class Matrix(QWidget):
    def __init__(self):
        super().__init__()
        self.m = None
        self.setMinimumSize(420, 360)

    def set_matrix(self, m):
        self.m = None if m is None else np.asarray(m, dtype=float)
        self.update()

    def paintEvent(self, _):
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        n = len(POSES)
        lw, th = 84, 26
        cell = max(10, min((self.width() - lw) / n, (self.height() - th) / n))
        p.setFont(T.font(10, 400, True))
        for i, name in enumerate(POSES):
            p.setPen(QColor(T.TEXT3))
            p.drawText(QRectF(lw + i * cell, 0, cell, th), Qt.AlignCenter, POSE_SHORT[name])
            p.drawText(QRectF(0, th + i * cell, lw - 8, cell), Qt.AlignRight | Qt.AlignVCenter, POSE_SHORT[name])
        if self.m is None or self.m.shape != (n, n):
            return
        off = self.m.copy()
        np.fill_diagonal(off, 0)
        worst = np.unravel_index(off.argmax(), off.shape) if off.max() > 0 else None
        p.setFont(T.font(11, 500, True))
        for r in range(n):
            for c in range(n):
                v = self.m[r, c]
                box = QRectF(lw + c * cell + 2, th + r * cell + 2, cell - 4, cell - 4)
                if r == c:
                    bg, fg = T.TEXT, T.BG
                elif worst == (r, c):
                    bg, fg = T.HILITE, T.BG
                elif v > 0:
                    bg, fg = T.CELL, T.TEXT
                else:
                    bg, fg = "#1b1b1d", T.TEXT3
                p.setPen(Qt.NoPen)
                p.setBrush(QColor(bg))
                p.drawRoundedRect(box, 5, 5)
                p.setPen(QColor(fg))
                p.drawText(box, Qt.AlignCenter, f"{v:.0f}" if v > 0 else "")


class TrainPage(QWidget):
    def __init__(self, win):
        super().__init__()
        self.win = win
        self.results, self.selected, self.job = {}, None, None
        self.btn = QPushButton("Train all")
        self.btn.setObjectName("primary")
        self.btn.clicked.connect(self.train)
        self.header = Header("Pose classifier", f"· {len(POSES)} poses", self.btn)

        # empty state
        empty = QWidget()
        el = QVBoxLayout(empty)
        el.addStretch()
        t = label("No data yet", 16, T.TEXT, 500)
        b = label("Record a few hundred samples per pose first.", 13, T.TEXT2)
        go = QPushButton("Collect data")
        go.setObjectName("primary")
        go.clicked.connect(lambda: win.goto(1))
        for w in (t, b):
            el.addWidget(w, 0, Qt.AlignHCenter)
        el.addSpacing(8)
        el.addWidget(go, 0, Qt.AlignHCenter)
        el.addStretch()

        # content
        content = QWidget()
        cl = QHBoxLayout(content)
        cl.setContentsMargins(0, 0, 0, 0)
        cl.setSpacing(20)
        c, l = card()
        self.mat_title = label("Confusion matrix", 12, T.TEXT3)
        self.matrix = Matrix()
        self.msg = label("Press Train all to compare the models.", 12, T.TEXT3)
        l.addWidget(self.mat_title)
        l.addWidget(self.matrix, 1)
        l.addWidget(self.msg)
        cl.addWidget(c, 1)
        right = QWidget()
        right.setFixedWidth(340)
        rl = QVBoxLayout(right)
        rl.setContentsMargins(0, 0, 0, 0)
        rl.setSpacing(12)
        stats = QHBoxLayout()
        stats.setSpacing(12)
        self.acc = label("—", 24, T.TEXT, 500)
        self.fc = label("—", 24, T.TEXT, 500)
        for name, w in (("Accuracy", self.acc), ("False clicks", self.fc)):
            c, l = card(name)
            l.addWidget(w)
            stats.addWidget(c)
        rl.addLayout(stats)
        c, l = card("Models")
        self.table = QTableWidget(0, 5)
        self.table.setHorizontalHeaderLabels(["Model", "Acc", "F1", "Time", ""])
        self.table.verticalHeader().hide()
        self.table.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self.table.setSelectionBehavior(QAbstractItemView.SelectRows)
        self.table.setShowGrid(False)
        self.table.horizontalHeader().setStretchLastSection(False)
        for i, w in enumerate((120, 48, 48, 56, 56)):
            self.table.setColumnWidth(i, w)
        self.table.cellClicked.connect(lambda r, _c: self.select(self.table.item(r, 0).text()))
        l.addWidget(self.table)
        rl.addWidget(c)
        rl.addStretch()
        cl.addWidget(right)

        self.stack = QStackedWidget()
        self.stack.addWidget(empty)
        self.stack.addWidget(content)
        lay = QVBoxLayout(self)
        lay.setContentsMargins(32, 28, 32, 28)
        lay.setSpacing(20)
        lay.addWidget(self.header)
        lay.addWidget(self.stack, 1)
        self.refresh()

    def has_data(self):
        try:
            return paths.DATA.exists() and sum(v[0] for v in dataset.counts(str(paths.DATA)).values()) > 0
        except Exception:
            return False

    def refresh(self):
        ok = self.has_data()
        self.stack.setCurrentIndex(1 if ok else 0)
        self.btn.setVisible(ok)
        if ok and not (self.job and self.job.isRunning()):
            saved = load_results()  # the wizard may have trained since
            if saved:
                self.on_done(saved)
                self.msg.setText("Results from the last training. Press Use to switch model.")

    def train(self):
        self.btn.setEnabled(False)
        self.btn.setText("Training…")
        self.msg.setText("Training in the background. Leave-one-person-out when there are two or more people.")
        self.job = TrainJob()
        self.job.done.connect(self.on_done)
        self.job.failed.connect(self.on_failed)
        self.job.start()

    def on_failed(self, text):
        self.btn.setEnabled(True)
        self.btn.setText("Train all")
        self.msg.setText(f"Training failed. {text}")

    def on_done(self, results):
        self.btn.setEnabled(True)
        self.btn.setText("Train all")
        self.results = results
        self.msg.setText("Rows are the true pose, each cell is the % of that row. Amber is the biggest confusion.")
        self.table.setRowCount(0)
        for name, r in results.items():
            row = self.table.rowCount()
            self.table.insertRow(row)
            vals = [name, f"{pct(r.accuracy):.1f}", f"{pct(r.macro_f1):.1f}", f"{getattr(r, 'predict_ms', 0):.1f} ms"]
            for i, v in enumerate(vals):
                it = QTableWidgetItem(v)
                if i:
                    it.setFont(T.font(12, 400, True))
                self.table.setItem(row, i, it)
            b = QPushButton("Use")
            b.setObjectName("use")
            b.clicked.connect(lambda _=False, n=name: self.use(n))
            self.table.setCellWidget(row, 4, b)
            self.table.setRowHeight(row, 34)
        best = max(results, key=lambda k: results[k].accuracy)
        self.select(best)
        self.mark_in_use()

    def mark_in_use(self):
        cur = self.win.model_name
        for i in range(self.table.rowCount()):
            n, b = self.table.item(i, 0).text(), self.table.cellWidget(i, 4)
            on = n == cur or (n == "Rules only" and cur == "rules only")
            b.setText("In use" if on else "Use")
            b.setEnabled(not on)

    def select(self, name):
        r = self.results.get(name)
        if r is None:
            return
        self.selected = name
        for i in range(self.table.rowCount()):
            if self.table.item(i, 0).text() == name:
                self.table.selectRow(i)
        self.mat_title.setText(f"Confusion matrix · {name}")
        self.matrix.set_matrix(r.confusion)
        self.acc.setText(f"{pct(r.accuracy):.1f}%")
        # proxy for false clicks: how often other poses get read as pinch_index
        m = np.asarray(r.confusion, dtype=float)
        j = POSES.index("pinch_index")
        self.fc.setText(f"{np.delete(m[:, j], j).mean():.1f}%")

    def use(self, name):
        try:
            use_model(self.win, name, self.results[name])
            self.mark_in_use()
            self.msg.setText(f"{name} is now used by the live view.")
        except Exception as e:
            self.msg.setText(f"Could not save the model. {e}")
