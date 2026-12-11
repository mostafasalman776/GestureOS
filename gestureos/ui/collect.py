from PySide6.QtWidgets import (QComboBox, QHBoxLayout, QLineEdit, QPushButton, QSpinBox, QVBoxLayout,
                               QWidget)

from .. import dataset, paths
from ..poses import POSES
from . import theme as T
from .widgets import Bar, CameraView, Header, card, label


class CollectPage(QWidget):
    def __init__(self, win):
        super().__init__()
        self.win = win
        self.last_run = 0
        again = QPushButton("Redo setup")
        again.clicked.connect(win.begin_setup)
        self.header = Header("Collect data", "", again)
        self.view = CameraView()
        self.view.button_clicked.connect(win.worker.retry)
        self.progress = Bar(T.ERR, 4)
        self.hint = label("Pick the pose, show it to the camera and move the hand a little while it records. "
                          "Each frame with the chosen hand in view is one sample. Record several people "
                          "and different distances for a model that holds up.", 13, T.TEXT2, wrap=True)

        right = QWidget()
        right.setFixedWidth(320)
        rl = QVBoxLayout(right)
        rl.setContentsMargins(0, 0, 0, 0)
        rl.setSpacing(12)
        c, l = card()
        self.name = QLineEdit("p1")
        self.hand = QComboBox()
        self.hand.addItems(["Right", "Left"])
        self.pose = QComboBox()
        self.pose.addItems(POSES)
        self.n = QSpinBox()
        self.n.setRange(10, 5000)
        self.n.setValue(300)
        for t, w in (("Participant", self.name), ("Hand", self.hand), ("Pose", self.pose), ("Samples", self.n)):
            row = QHBoxLayout()
            row.addWidget(label(t, 13, T.TEXT2))
            w.setFixedWidth(160)
            row.addWidget(w)
            l.addLayout(row)
        self.start = QPushButton("Start recording")
        self.start.setObjectName("primary")
        self.start.clicked.connect(self.toggle)
        self.undo = QPushButton("Undo run")
        self.undo.clicked.connect(self.undo_run)
        self.undo.setEnabled(False)
        row = QHBoxLayout()
        row.addWidget(self.start, 1)
        row.addWidget(self.undo)
        l.addLayout(row)
        rl.addWidget(c)
        c, self.counts_l = card("Samples per pose")
        self.rows = {}
        for p in POSES:
            name, cnt, bar = label(p, 12, T.TEXT2, mono=True), label("0", 12, T.TEXT, mono=True), Bar(T.TEXT2, 3)
            top = QHBoxLayout()
            top.addWidget(name)
            top.addStretch()
            top.addWidget(cnt)
            self.counts_l.addLayout(top)
            self.counts_l.addWidget(bar)
            self.rows[p] = (cnt, bar)
        rl.addWidget(c)
        rl.addStretch()

        left = QVBoxLayout()
        left.setSpacing(12)
        left.addWidget(self.view)
        left.addWidget(self.progress)
        left.addWidget(self.hint)
        left.addStretch()
        body = QHBoxLayout()
        body.setSpacing(20)
        body.addLayout(left, 1)
        body.addWidget(right)
        lay = QVBoxLayout(self)
        lay.setContentsMargins(32, 28, 32, 28)
        lay.setSpacing(20)
        lay.addWidget(self.header)
        lay.addLayout(body, 1)
        self.recording = False
        self.refresh()

    def refresh(self):
        try:
            counts = dataset.counts(str(paths.DATA)) if paths.DATA.exists() else {}
        except Exception:
            counts = {}
        top = max([v[0] for v in counts.values()] + [1])
        total = 0
        for p, (cnt, bar) in self.rows.items():
            n = counts.get(p, (0, 0))[0]
            total += n
            cnt.setText(str(n))
            bar.set_value(n / top)
        self.header.set_suffix(f"· {total} samples")

    def toggle(self):
        w = self.win.worker
        if self.recording:
            w.collect_stop()
            return
        who = self.name.text().strip()
        if not who:
            self.hint.setText("Enter a participant name first.")
            return
        self.recording = True
        self.start.setText("Stop recording")
        self.progress.set_value(0)
        w.collect_start(self.pose.currentText(), self.hand.currentText(), self.n.value(), who)

    def on_recorded(self, count, target, done):
        self.view.set_chip(f"recording · {count} / {target}" if not done else "")
        self.progress.set_value(count / max(target, 1))
        if done:
            self.recording = False
            self.start.setText("Start recording")
            self.last_run = count
            self.undo.setEnabled(count > 0)
            self.refresh()

    def undo_run(self):
        if not self.last_run or not paths.DATA.exists():
            return
        lines = paths.DATA.read_text().splitlines(keepends=True)
        keep = max(1, len(lines) - self.last_run)   # row 0 is the header
        paths.DATA.write_text("".join(lines[:keep]))
        self.last_run = 0
        self.undo.setEnabled(False)
        self.progress.set_value(0)
        self.refresh()

    def on_frame(self, img):
        self.view.set_frame(img)

    def on_error(self, msg):
        if msg:
            self.view.set_message("Camera not available", msg, "Try again")
        else:
            self.view.clear_message()

    def on_status(self, st):
        self.view.set_stats(f"{st['fps']:.0f} fps · {st['ms']:.0f} ms")
        self.view.set_note("" if st["n_hands"] else "No hand in frame")
