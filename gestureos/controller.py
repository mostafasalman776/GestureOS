"""Applies Actions to the OS: mouse via pyautogui, volume via pycaw. dry=True does nothing."""
import ctypes
import os

import pyautogui

from .gestures import (DoubleClick, DragEnd, DragStart, LeftClick, Letter, Move, Paused, PlayPause, RightClick, Scroll,
                       SeekBack, SeekForward,
                       SetVolume, ToggleMute)

pyautogui.FAILSAFE = False   # the cursor reaches screen corners by design; Space pauses control
pyautogui.PAUSE = 0

APPS = {"B": "brave.exe", "S": "spotify:", "O": "explorer.exe", "N": "notepad.exe"}  # ShellExecute finds these by name


def _foreign_window():
    """The foreground window, unless it is ours: a W drawn while looking at GestureOS must not close it."""
    u = ctypes.windll.user32
    hwnd, pid = u.GetForegroundWindow(), ctypes.c_ulong()
    u.GetWindowThreadProcessId(hwnd, ctypes.byref(pid))
    return hwnd if hwnd and pid.value != os.getpid() else None


class OSController:
    def __init__(self, dry: bool = False):
        self.dry = dry
        self.w, self.h = pyautogui.size()
        self.dragging = False
        self.volume = None
        self.level = 0.0
        if not dry:
            self._init_volume()

    def _init_volume(self):
        try:
            import comtypes
            comtypes.CoInitialize()   # this runs in the worker thread
            from comtypes import CLSCTX_ALL
            from pycaw.pycaw import AudioUtilities, IAudioEndpointVolume
            dev = AudioUtilities.GetSpeakers()
            if hasattr(dev, "EndpointVolume"):
                self.volume = dev.EndpointVolume
            else:
                iface = dev.Activate(IAudioEndpointVolume._iid_, CLSCTX_ALL, None)
                self.volume = ctypes.cast(iface, ctypes.POINTER(IAudioEndpointVolume))
            self.level = float(self.volume.GetMasterVolumeLevelScalar())
        except Exception:
            self.volume = None   # volume control stays off, mouse still works

    def cursor(self):
        # real cursor as 0..1, the inverse of Move; None in dry runs so the FSM keeps its own
        if self.dry:
            return None
        x, y = pyautogui.position()
        return min(max(x / (self.w - 1), 0.0), 1.0), min(max(y / (self.h - 1), 0.0), 1.0)

    def apply(self, a):
        if isinstance(a, SetVolume):
            self.level = a.level
        if self.dry:
            return
        if isinstance(a, Move):
            pyautogui.moveTo(int(a.x * (self.w - 1)), int(a.y * (self.h - 1)), _pause=False)
        elif isinstance(a, LeftClick):
            pyautogui.click()
        elif isinstance(a, DoubleClick):
            pyautogui.doubleClick()
        elif isinstance(a, RightClick):
            pyautogui.click(button="right")
        elif isinstance(a, DragStart):
            pyautogui.mouseDown()
            self.dragging = True
        elif isinstance(a, DragEnd):
            pyautogui.mouseUp()
            self.dragging = False
        elif isinstance(a, Letter) and a.ch in APPS:
            try:
                os.startfile(APPS[a.ch])
            except OSError:
                pass  # app not installed: the toast already said what was tried
        elif isinstance(a, Letter) and a.ch in ("W", "M") and (hwnd := _foreign_window()):
            if a.ch == "W":
                ctypes.windll.user32.PostMessageW(hwnd, 0x0010, 0, 0)  # WM_CLOSE: the app may still ask to save
            else:
                ctypes.windll.user32.ShowWindow(hwnd, 6)  # SW_MINIMIZE
        elif isinstance(a, PlayPause):
            pyautogui.press("playpause")  # Windows sends it to the last media session: browser, Spotify, ...
        elif isinstance(a, (SeekForward, SeekBack)):
            pyautogui.press("right" if isinstance(a, SeekForward) else "left")  # players skip on the arrows; goes to the front window
        elif isinstance(a, Scroll):
            pyautogui.scroll(a.clicks * 120)
        elif isinstance(a, SetVolume) and self.volume:
            self.volume.SetMasterVolumeLevelScalar(max(0.0, min(1.0, a.level)), None)
        elif isinstance(a, ToggleMute) and self.volume:
            self.volume.SetMute(0 if self.volume.GetMute() else 1, None)

    @property
    def muted(self):
        return bool(self.volume and self.volume.GetMute())

    def release(self):
        """Let go of a held drag, used when control is switched off."""
        if self.dragging and not self.dry:
            pyautogui.mouseUp()
        self.dragging = False
