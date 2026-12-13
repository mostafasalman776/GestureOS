"""First-run wizard: record every pose with a drawing to copy, then train and pick the model."""
import time

from PySide6.QtCore import Qt, QTimer, Signal
from PySide6.QtWidgets import (QHBoxLayout, QLabel, QPushButton, QStackedWidget, QVBoxLayout, QWidget)

from .. import paths
from . import theme as T
from .pose_art import PoseArt
from .train import TrainJob, pct, use_model
from .widgets import Bar, CameraView, card, label

SAMPLES = 150  # about 5 s per pose at 30 fps
STEPS = [  # pose, hand, title, how to do it
    ("point", "Right", "Point", "Raise your index finger. The other fingers stay closed."),
    ("pinch_index", "Right", "Pinch index", "Raise your index, then touch it with your thumb."),
    ("pinch_middle", "Right", "Pinch middle", "Touch your thumb to your middle finger. Keep the index up."),
    ("two_fingers", "Right", "Two fingers", "Index and middle up together, thumb tucked in."),
    ("open_palm", "Right", "Open palm", "Open your whole hand, fingers spread."),
    ("fist", "Right", "Fist", "Close your hand into a fist."),
    ("volume", "Left", "Volume", "Thumb and index apart like the letter L. Open and close them a little."),
    ("fist", "Left", "Fist", "Close your left hand into a fist."),
    ("none", "Right", "Relaxed hand", "Let your hand rest, fingers half bent, not doing any pose."),
]
TICK = "✓"


class SetupPage(QWidget):
    finished = Signal()

    def __init__(self, win):
        super().__init__()
        self.win = win
        self.step, self.recording, self.cancelling, self.job = 0, False, False, None
        self.tick = QTimer(self, interval=1000, timeout=self._count)

        lay = QHBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(0)
        lay.addWidget(self._rail())
        self.pages = QStackedWidget()
        self.pages.addWidget(self._record_view())
        self.pages.addWidget(self._done_view())
        lay.addWidget(self.pages, 1)

    # ---- layout
    def _rail(self):
        sb = QWidget()
        sb.setObjectName("sidebar")
        sb.setFixedWidth(248)
        l = QVBoxLayout(sb)
        l.setContentsMargins(16, 20, 16, 20)
        l.setSpacing(2)
        l.addWidget(label("  GestureOS", 15, T.TEXT, 500))
        l.addSpacing(20)
        l.addWidget(label("  First setup", 12, T.TEXT3))
        l.addSpacing(6)
        self.rail = []
        for i, (_, hand, title, _) in enumerate(STEPS):
            row = QHBoxLayout()
            row.setContentsMargins(8, 6, 8, 6)
            n, t, h = label(str(i + 1), 12, T.TEXT3, mono=True), label(title, 13, T.TEXT3), label(hand, 11, T.TEXT3, mono=True)
            n.setFixedWidth(20)
            row.addWidget(n)
            row.addWidget(t, 1)
            row.addWidget(h)
            l.addLayout(row)
            self.rail.append((n, t))
        l.addStretch()
        l.addWidget(label("About 2 minutes. The app learns your hands before it takes control.", 12, T.TEXT3, wrap=True))
        return sb

    def _mark_rail(self, cur):
        for k, (n, t) in enumerate(self.rail):
            col = T.TEXT if k == cur else (T.TEXT2 if k < cur else T.TEXT3)
            n.setText(TICK if k < cur else str(k + 1))
            n.setStyleSheet(f"color:{T.POS if k < cur else col};")
            t.setStyleSheet(f"color:{col};")

    def _record_view(self):
        w = QWidget()
        self.title = label("", 26, T.TEXT, 500)
        self.stepno = label("", 12, T.TEXT2, mono=True)
        top = QHBoxLayout()
        top.addWidget(self.title)
        top.addStretch()
        top.addWidget(self.stepno)

        c, cl = card("Do this pose")
        c.setFixedWidth(340)
        self.art = PoseArt()
        self.art.setFixedHeight(280)
        self.pose_name = label("", 18, T.TEXT, 500)
        self.pose_hint = label("", 13, T.TEXT2, wrap=True)
        cl.addWidget(self.art)
        cl.addWidget(self.pose_name)
        cl.addWidget(self.pose_hint)
        cl.addStretch()

        self.view = CameraView()
        self.view.button_clicked.connect(self.win.worker.retry)
        self.big = QLabel("", self.view)
        self.big.setAlignment(Qt.AlignCenter)
        self.big.setFont(T.font(96, 500))
        self.big.setStyleSheet(f"color:{T.TEXT};background:rgba(15,15,16,110);border-radius:14px;")
        self.big.hide()
        self.view.box_height.connect(lambda _: self.big.setGeometry(self.view._box().toRect()))
        self.bar = Bar(T.TEXT, 4)
        self.help = label("", 13, T.TEXT2, wrap=True)
        self.redo = QPushButton("Redo this pose")
        self.redo.clicked.connect(self.redo_step)
        right = QVBoxLayout()
        right.setSpacing(12)
        right.addWidget(self.view, 1)
        right.addWidget(self.bar)
        right.addWidget(self.help)
        right.addWidget(self.redo, 0, Qt.AlignLeft)
        right.addStretch()

        body = QHBoxLayout()
        body.setSpacing(24)
        body.addWidget(c, 0, Qt.AlignTop)
        body.addLayout(right, 1)
        lay = QVBoxLayout(w)
        lay.setContentsMargins(32, 28, 32, 28)
        lay.setSpacing(20)
        lay.addLayout(top)
        lay.addLayout(body, 1)
        return w

    def _done_view(self):
        w = QWidget()
        c, l = card()
        c.setFixedWidth(560)
        self.done_title = label("Training your model", 26, T.TEXT, 500)
        self.done_text = label("", 13, T.TEXT2, wrap=True)
        self.rows = QVBoxLayout()
        self.rows.setSpacing(6)
        self.start_btn = QPushButton("Start using GestureOS")
        self.start_btn.setObjectName("primary")
        self.start_btn.clicked.connect(self.finished)
        self.again = QPushButton("Redo setup")
        self.again.clicked.connect(self.begin)
        btns = QHBoxLayout()
        btns.addWidget(self.start_btn, 1)
        btns.addWidget(self.again)
        l.setContentsMargins(32, 28, 32, 28)
        l.setSpacing(16)
        for x in (self.done_title, self.done_text):
            l.addWidget(x)
        l.addLayout(self.rows)
        l.addLayout(btns)
        lay = QVBoxLayout(w)
        lay.addStretch()
        lay.addWidget(c, 0, Qt.AlignHCenter)
        lay.addStretch()
        return w

    # ---- flow
    def begin(self):
        self.who = time.strftime("user-%Y%m%d-%H%M")  # one participant per setup run, for leave-one-person-out
        self.pages.setCurrentIndex(0)
        self._show_step(0)

    def _show_step(self, i):
        self.step = i
        pose, hand, title, how = STEPS[i]
        self._mark_rail(i)
        self.title.setText(f"{title}  ·  {hand.lower()} hand")
        self.stepno.setText(f"step {i + 1} of {len(STEPS)}")
        self.art.set_pose(pose, hand == "Left")
        self.pose_name.setText(title)
        self.pose_hint.setText(how)
        self.bar.set_value(0)
        self.view.set_chip("")
        self.redo.hide()
        self.help.setText("Recording starts when the count ends. Hold the pose and move your hand around "
                          "the frame, closer and farther.")
        self.left = 3
        self._show_big(str(self.left))
        self.tick.start()

    def _show_big(self, text):
        self.big.setText(text)
        self.big.setVisible(bool(text))
        self.big.setGeometry(self.view._box().toRect())

    def _count(self):
        self.left -= 1
        if self.left > 0:
            self._show_big(str(self.left))
            return
        self.tick.stop()
        self._show_big("")
        pose, hand, _, _ = STEPS[self.step]
        self.recording = True
        self.redo.show()
        self.help.setText("Keep moving the hand slowly. Recording waits if no hand is in the frame.")
        self.win.worker.collect_start(pose, hand, SAMPLES, self.who)

    def redo_step(self):
        if self.recording:
            self.cancelling = True
            self.win.worker.collect_cancel()
        else:
            self._show_step(self.step)

    def on_recorded(self, count, target, done):
        if not self.recording:
            return
        if not done:
            self.bar.set_value(count / max(target, 1))
            self.view.set_chip(f"recording · {count} / {target}")
            return
        self.recording = False
        if self.cancelling:
            self.cancelling = False
            self._show_step(self.step)
        elif self.step + 1 < len(STEPS):
            self._show_step(self.step + 1)
        else:
            self._train()

    def _train(self):
        self.pages.setCurrentIndex(1)
        self._mark_rail(len(STEPS))
        self.done_title.setText("Training your model")
        self.done_text.setText("Comparing SVM, random forest and k-NN on your samples. This takes under a minute.")
        self.start_btn.setEnabled(False)
        self.again.setEnabled(False)  # a second run would drop the running TrainJob
        while self.rows.count():
            self.rows.takeAt(0).widget().deleteLater()
        self.job = TrainJob()
        self.job.done.connect(self._trained)
        self.job.failed.connect(self._failed)
        self.job.start()

    def _failed(self, text):
        self.done_title.setText("Training failed")
        self.done_text.setText(f"{text}. The app will use the built-in rules. You can train again from Train and evaluate.")
        self._finish_setup()

    def _trained(self, results):
        self.results = results
        best = max(results, key=lambda k: results[k].macro_f1)
        self.use_btns = {}
        for name in sorted(results, key=lambda k: -results[k].macro_f1):
            r = results[name]
            row = QHBoxLayout()
            row.addWidget(label(name, 13, T.TEXT if name == best else T.TEXT2), 1)
            row.addWidget(label(f"{pct(r.macro_f1):.1f}", 12, T.TEXT2, mono=True))
            bar = Bar(T.TEXT if name == best else T.TEXT3, 4)
            bar.setFixedWidth(140)
            bar.set_value(pct(r.macro_f1) / 100)
            row.addWidget(bar)
            b = QPushButton("Use")
            b.setObjectName("use")
            b.setFixedWidth(72)
            b.clicked.connect(lambda _=False, n=name: self._use(n))
            row.addWidget(b)
            self.use_btns[name] = b
            holder = QWidget()
            holder.setLayout(row)
            self.rows.addWidget(holder)
        try:
            self._use(best)
            self.done_title.setText("Your model is ready")
            self.done_text.setText(f"F1 on held-out samples. {best} scored best, so it is in use. "
                                   "Press Use to pick another one, now or later from Train and evaluate.")
        except Exception as e:
            self.done_title.setText("Could not save the model")
            self.done_text.setText(f"{e}. The app will use the built-in rules.")
        self._finish_setup()

    def _use(self, name):
        use_model(self.win, name, self.results[name])
        for n, b in self.use_btns.items():
            b.setText("In use" if n == name else "Use")
            b.setEnabled(n != name)

    def _finish_setup(self):
        paths.SETUP_DONE.parent.mkdir(parents=True, exist_ok=True)
        paths.SETUP_DONE.write_text(time.strftime("%Y-%m-%d %H:%M"))
        self.start_btn.setEnabled(True)
        self.again.setEnabled(True)

    # ---- worker feed
    def on_frame(self, img):
        self.view.set_frame(img)
        if self.big.isVisible():
            self.big.setGeometry(self.view._box().toRect())

    def on_status(self, st):
        self.view.set_stats(f"{st['fps']:.0f} fps")
        hand = STEPS[self.step][1].lower()
        self.view.set_note("" if st["n_hands"] else f"Show your {hand} hand to the camera")

    def on_error(self, msg):
        if msg:
            self.view.set_message("Camera not available", msg, "Try again")
        else:
            self.view.clear_message()
