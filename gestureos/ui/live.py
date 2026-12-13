import time

from PySide6.QtCore import Qt
from PySide6.QtWidgets import QHBoxLayout, QPushButton, QVBoxLayout, QWidget

from . import theme as T
from ..letters import LABELS as LETTERS
from .widgets import POSE_LABEL, Bar, CameraView, Header, card, label


class LivePage(QWidget):
    def __init__(self, win):
        super().__init__()
        self.win = win
        self.log = []
        self.btn = QPushButton("Pause control")
        self.btn.setObjectName("primary")
        self.btn.clicked.connect(win.toggle_control)
        self.header = Header("Live", "", self.btn)
        self.view = CameraView()
        self.view.button_clicked.connect(win.worker.retry)

        right = QWidget()
        right.setFixedWidth(272)
        rl = QVBoxLayout(right)
        rl.setContentsMargins(0, 0, 0, 0)
        rl.setSpacing(12)
        c, l = card()
        self.m_title = label("", 12, T.TEXT3)
        self.m_big = label("No hand", 22, T.TEXT, 500)
        self.m_sub = label("", 12, T.TEXT3, mono=True)
        for w in (self.m_title, self.m_big, self.m_sub):
            l.addWidget(w)
        rl.addWidget(c)
        c, l = card()
        self.v_title = label("", 12, T.TEXT3)
        self.v_big = label("0%", 22, T.TEXT, 500)
        self.v_bar = Bar(T.TEXT)
        self.v_sub = label("", 12, T.TEXT3, mono=True)
        for w in (self.v_title, self.v_big, self.v_bar, self.v_sub):
            l.addWidget(w)
        rl.addWidget(c)
        c, l = card("Letters · pinky up, draw, fold")
        l.addWidget(label("\n".join(f"{k}   {v}" for k, v in LETTERS.items()),
                          12, T.TEXT2, mono=True))
        rl.addWidget(c)
        c, l = card("Recent actions")
        self.log_lbl = label("Nothing yet", 12, T.TEXT2, mono=True)
        l.addWidget(self.log_lbl)
        l.addStretch()
        rl.addWidget(c, 1)

        body = QHBoxLayout()
        body.setSpacing(20)
        body.addWidget(self.view, 1)
        self.view.box_height.connect(lambda h: right.setFixedHeight(max(h, right.minimumSizeHint().height())))
        body.addWidget(right, 0, Qt.AlignTop)
        lay = QVBoxLayout(self)
        lay.setContentsMargins(32, 28, 32, 28)
        lay.setSpacing(20)
        lay.addWidget(self.header)
        lay.addLayout(body, 1)
        lay.addStretch()  # the picture stops at 4:3; spare height goes below it, not around the header
        self.refresh_titles()

    def refresh_titles(self):
        s = self.win.settings
        other = "Left" if s.mouse_hand == "Right" else "Right"
        self.m_title.setText(f"Mouse · {s.mouse_hand.lower()} hand")
        self.v_title.setText(f"Volume · {other.lower()} hand")

    def on_frame(self, img):
        self.view.set_frame(img)

    def on_error(self, msg):
        if msg:
            self.view.set_message("Camera not available", msg, "Try again")
        else:
            self.view.clear_message()

    def on_log(self, text):
        self.log = ([f"{time.strftime('%H:%M:%S')}  {text}"] + self.log)[:8]
        self.log_lbl.setText("\n".join(self.log))

    def on_status(self, st):
        n = st["n_hands"]
        self.header.set_suffix(f"· {n} hand{'s' if n != 1 else ''}")
        self.view.set_stats(f"{st['fps']:.0f} fps · {st['ms']:.0f} ms")
        self.btn.setText("Resume control" if not st["control_on"] else "Pause control")
        self.view.set_note("Paused · open palm or Space" if st["paused"] else
                           "Drawing a letter · fold the pinky to finish" if st.get("drawing") else
                           "No hand in frame" if n == 0 else "")
        m = st["mouse"]
        if m:
            self.m_big.setText(POSE_LABEL.get(m["pose"], m["pose"]))
            self.m_sub.setText(f"{m['pose'].split('_')[0]} {m['conf']:.2f} · {m['streak']}/{m['n']} frames")
        else:
            self.m_big.setText("No hand")
            self.m_sub.setText("")
        self.v_big.setText(f"{round(st['level'] * 100)}%")
        self.v_bar.set_value(st["level"])
        v = st["volume"]
        self.v_sub.setText(f"{v['pose']} {v['conf']:.2f}" if v else "")
