import os
import sys

from PySide6.QtCore import QTimer
from PySide6.QtWidgets import QApplication

from gestureos import paths, settings as settings_mod
from gestureos.ui import theme
from gestureos.ui.main_window import MainWindow


def main():
    app = QApplication(sys.argv)
    theme.init_fonts()
    app.setFont(theme.font(13))
    app.setStyleSheet(theme.qss())
    win = MainWindow(settings_mod.load(str(paths.SETTINGS)), dry=bool(os.environ.get("GESTUREOS_DRY")))
    win.show()
    win.worker.start()
    ms = os.environ.get("GESTUREOS_AUTOCLOSE_MS")   # smoke tests: close after N ms
    if ms:
        QTimer.singleShot(int(ms), win.close)
    return app.exec()


if __name__ == "__main__":
    sys.exit(main())
