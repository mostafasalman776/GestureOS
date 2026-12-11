"""Graphite design tokens and the application stylesheet."""
from PySide6.QtGui import QFont, QFontDatabase

BG, SIDEBAR, CARD, RAISED = "#141415", "#0f0f10", "#19191b", "#232325"
HAIR = "rgba(237,237,237,20)"
TEXT, TEXT2, TEXT3 = "#ededed", "#a1a1a6", "#85858b"
ERR, POS, HILITE = "#e5484d", "#4cc38a", "#f5b84a"
CELL = "#2e2e31"
THUMB, INDEX, MIDDLE, RING, PINKY, PALM = "#f5b84a", "#5fc7f0", "#a78bfa", "#6ee7a8", "#f472b6", "#5f5e5a"
FINGERS = [("thumb", THUMB), ("index", INDEX), ("middle", MIDDLE), ("ring", RING), ("pinky", PINKY)]

UI_FONT = "Segoe UI"
MONO_FONT = "Consolas"


def init_fonts():
    global UI_FONT, MONO_FONT
    fams = set(QFontDatabase.families())
    UI_FONT = "Geist" if "Geist" in fams else "Segoe UI"
    MONO_FONT = "Geist Mono" if "Geist Mono" in fams else "Consolas"


def font(size=13, weight=400, mono=False) -> QFont:
    f = QFont(MONO_FONT if mono else UI_FONT)
    f.setPixelSize(size)
    f.setWeight(QFont.Weight(weight))
    return f


def qss() -> str:
    return f"""
* {{ color: {TEXT}; }}
QMainWindow, #root {{ background: {BG}; }}
QLabel {{ background: transparent; }}
#sidebar {{ background: {SIDEBAR}; border-right: 1px solid {HAIR}; }}
#card {{ background: {CARD}; border: 1px solid {HAIR}; border-radius: 12px; }}
#card QLabel {{ border: none; }}
QPushButton {{ background: {RAISED}; border: 1px solid {HAIR}; border-radius: 8px; padding: 7px 14px; }}
QPushButton:hover {{ background: #2b2b2e; }}
QPushButton:disabled {{ color: {TEXT3}; background: {CARD}; }}
QPushButton#primary {{ background: {TEXT}; color: {BG}; border: none; font-weight: 500; }}
QPushButton#primary:hover {{ background: #ffffff; }}
QPushButton#primary:disabled {{ background: #55555a; color: {BG}; }}
QPushButton#nav {{ background: transparent; border: none; text-align: left; padding: 0 12px;
    height: 36px; color: {TEXT2}; }}
QPushButton#nav:hover {{ background: #181819; }}
QPushButton#nav:checked {{ background: {RAISED}; color: {TEXT}; }}
QPushButton#use {{ padding: 3px 10px; }}
#keycap {{ background: {RAISED}; border: 1px solid {HAIR}; border-radius: 4px; padding: 1px 6px;
    color: {TEXT2}; font-family: '{MONO_FONT}'; font-size: 11px; }}
QLineEdit, QSpinBox, QDoubleSpinBox, QComboBox {{ background: {RAISED}; border: 1px solid {HAIR};
    border-radius: 8px; padding: 6px 10px; min-height: 18px; selection-background-color: #3a3a3e; }}
QSpinBox, QDoubleSpinBox {{ padding-right: 4px; }}
QComboBox::drop-down {{ border: none; width: 22px; }}
QComboBox QAbstractItemView {{ background: {RAISED}; border: 1px solid {HAIR}; selection-background-color: #34343a;
    outline: none; }}
QCheckBox::indicator {{ width: 36px; height: 20px; border-radius: 10px; background: #3a3a3e; }}
QCheckBox::indicator:checked {{ background: {TEXT}; }}
QTableWidget {{ background: transparent; border: none; gridline-color: transparent; outline: none; }}
QTableWidget::item {{ border-bottom: 1px solid {HAIR}; padding: 4px 6px; }}
QTableWidget::item:selected {{ background: {RAISED}; color: {TEXT}; }}
QHeaderView::section {{ background: transparent; border: none; border-bottom: 1px solid {HAIR};
    color: {TEXT3}; padding: 4px 6px; text-align: left; }}
QScrollArea {{ background: transparent; border: none; }}
QScrollBar:vertical {{ background: transparent; width: 8px; }}
QScrollBar::handle:vertical {{ background: #3a3a3e; border-radius: 4px; min-height: 24px; }}
QScrollBar::add-line, QScrollBar::sub-line {{ height: 0; }}
QToolTip {{ background: {RAISED}; color: {TEXT}; border: 1px solid {HAIR}; }}
"""
