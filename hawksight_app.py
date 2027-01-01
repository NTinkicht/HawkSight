"""HawkSight – Gas Cylinder Detection  (GUI entry point)"""

from __future__ import annotations

import json
import math
import os
import queue
import threading
import time
from datetime import datetime
from pathlib import Path
from typing import Callable, Optional

import cv2
import numpy as np
import tkinter as tk
import tkinter.font as tkfont
from tkinter import ttk
from PIL import Image, ImageTk

from src.core import (
    CONF_MAX, CONF_MIN, DEFAULT_CONF,
    DetectionModel, DetectionResult, ModelChoice, ReplayBuffer,
    SystemController, VideoSource, available_models, list_cameras,
)
from sanad.app_agent import SanadAppAgent
from sanad.voice import Ears, Mouth, VoiceUnavailable, is_arabic

# ─── Paths and settings ──────────────────────────────────────────────────────

_ROOT      = Path(__file__).parent
ASSETS_DIR = _ROOT / "assets"
LOGO_PNG   = ASSETS_DIR / "HawkSight_Logo_Blue.png"
LOGO_ICO   = ASSETS_DIR / "HawkSight_Logo_Blue.ico"
SNAP_DIR   = _ROOT / "snapshots"
# Choices remembered between runs (git-ignored).
SETTINGS_FILE = _ROOT / "settings.json"
REPLAY_SECONDS = 15                      # default "Replay time"
REPLAY_MIN, REPLAY_MAX, REPLAY_STEP = 5, 60, 5
# On a laptop, camera 0 is the built-in one. Used when the scan finds nothing.
LAPTOP_CAMERA = 0
APP_TITLE = "HawkSight — Gas Cylinder Detection"


def camera_label(index: int) -> str:
    return f"Camera {index} (laptop)" if index == LAPTOP_CAMERA else f"Camera {index}"


def plural(n: int, word: str) -> str:
    return f"{n} {word}" if n == 1 else f"{n} {word}s"


def replay_text(seconds: int) -> str:
    return f"⏪  Replay last {seconds}s"


def load_settings() -> dict:
    """Saved choices, or {} when the file is missing or unreadable."""
    try:
        data = json.loads(SETTINGS_FILE.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return data if isinstance(data, dict) else {}


def save_settings(settings: dict):
    SETTINGS_FILE.write_text(json.dumps(settings, indent=2), encoding="utf-8")


def clean_replay_seconds(value) -> int:
    """Round to the nearest step and keep within 5–60 s; junk gives 15."""
    try:
        v = round(float(value) / REPLAY_STEP) * REPLAY_STEP
    except (TypeError, ValueError, OverflowError):
        return REPLAY_SECONDS
    return min(max(v, REPLAY_MIN), REPLAY_MAX)


# ─── Keyboard shortcuts ──────────────────────────────────────────────────────
# Shortcuts that can be changed in Settings › Controls:
# (action, name shown, default key). Keys are Tk keysyms; letters are kept
# lowercase and work with Caps Lock too. Esc is fixed: it exits full screen
# and cancels a key change.

SHORTCUTS = (("start",      "Start",         "s"),
             ("stop",       "Stop",          "x"),
             ("shot",       "Screenshot",    "p"),
             ("replay",     "Replay",        "r"),
             ("continue",   "Continue live", "c"),
             ("talk",       "Talk",          "v"),
             ("fullscreen", "Full screen",   "F9"))
DEFAULT_KEYS = {action: key for action, _, key in SHORTCUTS}
SHORTCUT_NAMES = {action: name for action, name, _ in SHORTCUTS}
# Pressing one of these while choosing a key is ignored (keeps waiting).
IGNORED_KEYS = {"Shift_L", "Shift_R", "Control_L", "Control_R", "Alt_L",
                "Alt_R", "Caps_Lock", "Num_Lock", "Scroll_Lock", "Win_L",
                "Win_R", "Super_L", "Super_R", "Meta_L", "Meta_R", "App", "??"}


def norm_key(keysym: str) -> str:
    return keysym.lower() if len(keysym) == 1 else keysym


def key_name(key: str) -> str:
    """How a key is shown: "P", "F9", "Space", "Esc"."""
    if key == "Escape":
        return "Esc"
    return key.upper() if len(key) == 1 else key[:1].upper() + key[1:]


def clean_keys(saved) -> dict:
    """Saved keys over the defaults; anything odd or doubled gives the defaults."""
    keys = dict(DEFAULT_KEYS)
    if not isinstance(saved, dict):
        return keys
    for action, key in saved.items():
        if (action in keys and isinstance(key, str) and key
                and key != "Escape" and key not in IGNORED_KEYS):
            keys[action] = norm_key(key)
    return keys if len(set(keys.values())) == len(keys) else dict(DEFAULT_KEYS)


# ─── Fonts and colours ───────────────────────────────────────────────────────

FONT = "Segoe UI"
MONO = "Consolas"


class Palette:
    """ Dark titanium with light blue, shared by every widget."""
    BG        = "#16191c"
    HEADER    = "#1c2024"
    PANEL     = "#23282d"
    CARD_BG   = "#2b3036"
    SEP       = "#4a525a"
    ACCENT    = "#6cc8ff"   # light blue
    ACCENT_LT = "#a3ddff"
    ACCENT_DK = "#3a8fc4"
    GREEN     = "#27ae67"   # muted, not neon
    GREEN_DK  = "#186a3b"
    RED       = "#c0392b"   # calmer red
    RED_DK    = "#6e1c16"
    FG        = "#f1f3f5"
    FG_MID    = "#c8cdd2"   # secondary text, ~7:1 on PANEL
    FG_DIM    = "#a5adb5"   # labels and hints, >= 4.5:1 on PANEL and CARD_BG
    FG_SOFT   = "#b5bcc3"   # messages on the video area
    WARN      = "#e8705f"

    # Detection light: blinks red while a cylinder is spotted.
    LIGHT_OFF = "#59626b"
    LIGHT_ON  = "#ff3b30"
    LIGHT_DIM = "#8a1c16"

    ON_GREEN  = "#ffffff"   # text on the Start / Continue buttons
    ON_ACCENT = "#06202f"   # text on top of ACCENT / ACCENT_LT
    ACTION    = "#6cc8ff"   # Scan and Send buttons
    ACTION_LT = "#a3ddff"
    ON_ACTION = "#06202f"
    SANAD     = "#6cc8ff"   # Sanad's name
    BUBBLE_SANAD    = "#3d454d"   # chat bubbles and the text in them
    BUBBLE_SANAD_FG = "#f1f3f5"
    BUBBLE_USER     = "#6cc8ff"
    BUBBLE_USER_FG  = "#06202f"
    OFF_FG    = "#7f8890"   # text on a disabled button
    BTN       = "#3a4249"   # quiet secondary buttons
    SELECT    = "#1f4f6b"   # selected text background
    SNAP      = "#5dade2"   # "screenshot saved" log lines
    VIDEO_BG  = "#101316"

    # Camera drawing shown while the video is idle.
    ICON_BODY = "#30373d"
    ICON_LINE = "#6b747d"
    ICON_TEXT = "#a5adb5"


# ─── Chat bubbles ────────────────────────────────────────────────────────────

class ChatView(tk.Canvas):
    """A scrolling chat with rounded bubbles: Sanad left, the user right.
    Right-click a bubble to copy its text."""

    PAD, GAP, RADIUS, MARGIN = 10, 12, 12, 8

    def __init__(self, parent, **kw):
        super().__init__(parent, highlightthickness=0, bd=0,
                         yscrollincrement=1, **kw)
        self._messages: list[dict] = []
        self.bind("<Configure>", lambda _: self._redraw())
        self.bind("<MouseWheel>", self._on_wheel)

    def _on_wheel(self, event):
        if self.yview() != (0.0, 1.0):       # nothing to scroll otherwise
            self.yview_scroll(int(-event.delta / 2), "units")

    def add(self, role: str, text: str, temporary: bool = False):
        self._messages.append(dict(
            role=role, text=text, temporary=temporary,
            time=datetime.now().strftime("%H:%M")))
        self._redraw()

    def drop_temporary(self):
        self._messages = [m for m in self._messages if not m["temporary"]]
        self._redraw()

    @property
    def text(self) -> str:
        return "\n".join(m["text"] for m in self._messages)

    def _redraw(self):
        self.delete("all")
        width = self.winfo_width()
        if width < 60:                       # not laid out yet
            return
        y = self.MARGIN
        for message in self._messages:
            y = self._draw(message, y, width) + self.GAP
        self.configure(scrollregion=(0, 0, width,
                                     max(y, self.winfo_height())))
        self.yview_moveto(1.0)

    def _draw(self, message: dict, y: int, width: int) -> int:
        P, pad, edge = Palette, self.PAD, self.MARGIN
        mine = message["role"] == "user"
        fill, color = ((P.BUBBLE_USER, P.BUBBLE_USER_FG) if mine
                       else (P.BUBBLE_SANAD, P.BUBBLE_SANAD_FG))
        side = width - edge if mine else edge
        name = self.create_text(
            side, y, anchor=tk.NE if mine else tk.NW, font=(FONT, 8),
            text=f"{'You' if mine else 'Sanad'}  {message['time']}",
            fill=P.FG_DIM)
        y = self.bbox(name)[3] + 3
        arabic = is_arabic(message["text"])
        label = self.create_text(
            0, 0, anchor=tk.NW, text=message["text"], fill=color,
            font=(FONT, 10), justify=tk.RIGHT if arabic else tk.LEFT,
            width=int(width * 0.84) - 2 * pad)
        x1, y1, x2, y2 = self.bbox(label)
        w, h = x2 - x1 + 2 * pad, y2 - y1 + 2 * pad - 4
        left = side - w if mine else side
        bubble = self._rounded(left, y, left + w, y + h, mine, fill)
        self.coords(label, left + pad - x1, y + pad - 2 - y1)
        self.tag_raise(label)
        for item in (bubble, label):
            self.tag_bind(item, "<Button-3>",
                          lambda _, t=message["text"]: self._copy(t))
        return y + h

    def _rounded(self, x1, y1, x2, y2, mine, fill):
        """A rounded box whose top corner nearest the speaker is squarer."""
        big = min(self.RADIUS, (y2 - y1) // 2)
        corners = ((x1, y1, 180, big if mine else 3),
                   (x2, y1, 270, 3 if mine else big),
                   (x2, y2, 0, big), (x1, y2, 90, big))
        points = []
        for cx, cy, start, r in corners:
            ox = cx + r if cx == x1 else cx - r
            oy = cy + r if cy == y1 else cy - r
            for step in range(0, 91, 10):
                angle = math.radians(start + step)
                points += [ox + r * math.cos(angle), oy + r * math.sin(angle)]
        return self.create_polygon(points, fill=fill, outline=fill)

    def _copy(self, text: str):
        self.clipboard_clear()
        self.clipboard_append(text)


# ─── DisplayManager ──────────────────────────────────────────────────────────

class DisplayManager:
    """Draws on the video canvas: frames scaled to fit, or a message."""

    def __init__(self, canvas: tk.Canvas):
        self._canvas = canvas
        self._photo:  Optional[ImageTk.PhotoImage] = None
        self._img_id: Optional[int] = None

    def _dims(self):
        # A canvas that isn't laid out yet reports a size of 1.
        w = self._canvas.winfo_width()
        h = self._canvas.winfo_height()
        return (w if w > 1 else 800), (h if h > 1 else 500)

    def render(self, bgr_frame: np.ndarray):
        """Show the frame as large as fits, centred on black."""
        w, h  = self._dims()
        rgb   = cv2.cvtColor(letterbox(bgr_frame, w, h), cv2.COLOR_BGR2RGB)
        photo = ImageTk.PhotoImage(image=Image.fromarray(rgb))
        if self._img_id is not None:
            self._canvas.itemconfig(self._img_id, image=photo)
            self._canvas.coords(self._img_id, w // 2, h // 2)
        else:
            self._img_id = self._canvas.create_image(
                w // 2, h // 2, anchor=tk.CENTER, image=photo
            )
        self._photo = photo  # Tk shows nothing once the PhotoImage is GC'd

    def draw_placeholder(self):
        self._canvas.delete("all")
        self._img_id = None
        w, h = self._dims()
        cx, cy = w // 2, h // 2

        # Camera body — visible against the softer dark background
        bw, bh = 144, 92
        self._canvas.create_rectangle(
            cx - bw // 2, cy - bh // 2,
            cx + bw // 2, cy + bh // 2,
            fill=Palette.ICON_BODY, outline=Palette.ICON_LINE, width=2,
        )
        # Viewfinder bump
        self._canvas.create_rectangle(
            cx - 26, cy - bh // 2 - 16,
            cx + 26, cy - bh // 2,
            fill=Palette.ICON_BODY, outline=Palette.ICON_LINE, width=2,
        )
        # Shutter button
        self._canvas.create_oval(
            cx + bw // 2 - 30, cy - bh // 2 + 8,
            cx + bw // 2 - 12, cy - bh // 2 + 24,
            fill=Palette.ICON_LINE, outline=Palette.ICON_LINE,
        )
        # Lens ring outer
        r = 32
        self._canvas.create_oval(
            cx - r, cy - r, cx + r, cy + r,
            fill=Palette.ICON_BODY, outline=Palette.ICON_LINE, width=2,
        )
        # Lens ring middle
        r2 = 20
        self._canvas.create_oval(
            cx - r2, cy - r2, cx + r2, cy + r2,
            fill=Palette.ICON_BODY, outline=Palette.ICON_LINE, width=1,
        )
        # Lens centre — accent dot
        r3 = 7
        self._canvas.create_oval(
            cx - r3, cy - r3, cx + r3, cy + r3,
            fill=Palette.ACCENT, outline="",
        )

        # Prompt text
        self._canvas.create_text(
            cx, cy + bh // 2 + 30,
            text="Ready!",
            fill=Palette.FG_SOFT, font=(FONT, 13, "bold"),
        )
        self._canvas.create_text(
            cx, cy + bh // 2 + 52,
            text="Press  ▶ Start  at the top to begin",
            fill=Palette.ICON_TEXT, font=(FONT, 9),
        )

    def show_message(self, title: str, hint: str = "",
                     color: str = Palette.FG_SOFT):
        self._canvas.delete("all")
        self._img_id = None
        w, h = self._dims()
        self._canvas.create_text(
            w // 2, h // 2 - (14 if hint else 0),
            text=title, fill=color, font=(FONT, 16, "bold"),
        )
        if hint:
            self._canvas.create_text(
                w // 2, h // 2 + 18, width=max(w - 80, 200),
                text=hint, fill=Palette.FG_SOFT, font=(FONT, 10),
                justify=tk.CENTER,
            )


def letterbox(frame: np.ndarray, target_w: int, target_h: int) -> np.ndarray:
    """`frame` scaled to fit target_w × target_h, centred on black bars."""
    h, w    = frame.shape[:2]
    scale   = min(target_w / w, target_h / h)
    nw, nh  = int(w * scale), int(h * scale)
    resized = cv2.resize(frame, (nw, nh), interpolation=cv2.INTER_AREA)
    canvas  = np.zeros((target_h, target_w, 3), dtype=np.uint8)
    y_off   = (target_h - nh) // 2
    x_off   = (target_w - nw) // 2
    canvas[y_off:y_off + nh, x_off:x_off + nw] = resized
    return canvas


def replay_overlay(frame: np.ndarray, t: float, length: float) -> np.ndarray:
    """Red "REPLAY m:ss / m:ss" tag in the top-left corner."""
    out  = frame.copy()
    tag  = (f"REPLAY  {int(t) // 60}:{int(t) % 60:02d} / "
            f"{int(length) // 60}:{int(length) % 60:02d}")
    font = cv2.FONT_HERSHEY_SIMPLEX
    scale = max(out.shape[1] / 1280, 0.4) * 0.8
    (tw, th), _ = cv2.getTextSize(tag, font, scale, 2)
    cv2.rectangle(out, (12, 12), (12 + tw + 20, 12 + th + 20),
                  (40, 40, 200), -1)
    cv2.putText(out, tag, (22, 22 + th), font, scale, (255, 255, 255), 2,
                cv2.LINE_AA)
    return out


# ─── PillButton ──────────────────────────────────────────────────────────────

class PillButton(tk.Canvas):
    """A small rounded button (Tk buttons can't have round corners), with a
    hover glow and a dimmed disabled look. invoke() does nothing while it is
    disabled, like tk.Button, so keyboard shortcuts can call it safely.
    `fit` lists other labels set_look() may show, so the width never jumps."""

    def __init__(self, parent, text: str, command, *, parent_bg: str,
                 bg: str, fg: str, hover_bg: str, hover_fg: str,
                 off_bg: str, off_fg: str, font=None, padx: int = 14,
                 pady: int = 6, fit: tuple = ()):
        font = font or (FONT, 9, "bold")
        f = tkfont.Font(font=font)
        w = max(f.measure(t) for t in (text, *fit)) + 2 * padx
        h = f.metrics("linespace") + 2 * pady
        super().__init__(parent, width=w, height=h, bg=parent_bg,
                         highlightthickness=0, bd=0)
        self._command = command
        self._colors = dict(bg=bg, fg=fg, hover_bg=hover_bg,
                            hover_fg=hover_fg, off_bg=off_bg, off_fg=off_fg)
        self._enabled = True
        self._hover   = False
        r = h // 2
        x1, y1, x2, y2 = 1, 1, w - 1, h - 1
        self._shape = self.create_polygon(
            x1 + r, y1, x2 - r, y1, x2, y1, x2, y1 + r, x2, y2 - r, x2, y2,
            x2 - r, y2, x1 + r, y2, x1, y2, x1, y2 - r, x1, y1 + r, x1, y1,
            smooth=True, outline="")
        self._text = self.create_text(w // 2, h // 2, text=text, font=font)
        self.bind("<Enter>", lambda _: self._set_hover(True))
        self.bind("<Leave>", lambda _: self._set_hover(False))
        self.bind("<ButtonRelease-1>", lambda _: self.invoke())
        self._paint()

    @property
    def enabled(self) -> bool:
        return self._enabled

    def set_enabled(self, enabled: bool):
        self._enabled = enabled
        self._paint()

    @property
    def text(self) -> str:
        return self.itemcget(self._text, "text")

    @property
    def fill(self) -> str:
        return self.itemcget(self._shape, "fill")

    def set_look(self, text: str, **colors):
        """Change the label and any of the colours given to __init__."""
        self.itemconfig(self._text, text=text)
        self._colors.update(colors)
        self._paint()

    def invoke(self):
        if self._enabled:
            self._command()

    def _set_hover(self, hover: bool):
        self._hover = hover
        self._paint()

    def _paint(self):
        c = self._colors
        if not self._enabled:
            bg, fg, cursor = c["off_bg"], c["off_fg"], ""
        elif self._hover:
            bg, fg, cursor = c["hover_bg"], c["hover_fg"], "hand2"
        else:
            bg, fg, cursor = c["bg"], c["fg"], "hand2"
        self.itemconfig(self._shape, fill=bg)
        self.itemconfig(self._text, fill=fg)
        self.config(cursor=cursor)


# ─── Blinker ─────────────────────────────────────────────────────────────────

class Blinker:
    """Calls paint(True), paint(False), paint(True), … every `ms` until
    stop(). The first paint(True) happens at start()."""

    def __init__(self, widget: tk.Misc, ms: int, paint: Callable[[bool], None]):
        self._widget = widget
        self._ms     = ms
        self._paint  = paint
        self._on     = False
        self._id: Optional[str] = None

    @property
    def running(self) -> bool:
        return self._id is not None

    def start(self):
        if self._id is None:
            self._on = False
            self._tick()

    def stop(self):
        if self._id is not None:
            self._widget.after_cancel(self._id)
            self._id = None

    def _tick(self):
        self._on = not self._on
        self._paint(self._on)
        self._id = self._widget.after(self._ms, self._tick)


# ─── HawkSightApp ─────────────────────────────────────────────────────────────

class HawkSightApp(tk.Tk):
    # Spacing scale (px): every gap in the layout is one of these.
    S1, S2, S3, S4 = 4, 8, 12, 16

    SIDEBAR_W = 320

    def __init__(self):
        super().__init__()
        self.title(APP_TITLE)
        self.configure(bg=Palette.BG)
        self.resizable(True, True)
        self.minsize(940, 620)
        self.geometry("1220x840")

        self._last_frame:     Optional[np.ndarray] = None
        self._last_log_count: int   = -1
        self._last_log_time:  float = 0.0
        self._poll_id:  Optional[str] = None
        self._models: list[ModelChoice] = available_models()
        self._choice = self._models[0]           # model picked in the dropdown
        self._cameras: list[int] = []        # indices found by the last scan
        self._camera:  Optional[int] = None  # selected camera index
        self._none_found = False             # last scan found no camera
        self._scanning = False
        self._starting = False
        self._is_fullscreen = False
        self._idle_msg: Optional[tuple] = None   # None = "Ready!" placeholder
        self._status_id: Optional[str] = None    # pending status-bar restore
        self._prefs = load_settings()
        self._replay = ReplayBuffer(seconds=clean_replay_seconds(
            self._prefs.get("replay_seconds", REPLAY_SECONDS)))
        self._keys = clean_keys(self._prefs.get("keys"))
        self._bound_keys: list[str] = []          # sequences bound on the window
        self._capturing: Optional[str] = None     # action waiting for a new key
        # Replay plays in the main video area until "Continue live".
        self._replay_frames: Optional[list] = None
        self._replay_i  = 0
        self._replay_id: Optional[str] = None

        self._load_icon()
        self._init_styles()
        self._build_ui()
        self._model      = DetectionModel(self._choice.path, conf=DEFAULT_CONF)
        self._controller = SystemController()
        self._display    = DisplayManager(self._canvas)
        self._alert_blink = Blinker(self, 500, self._paint_alert)
        self._badge_blink = Blinker(self, 900, lambda on: self._badge.config(
            fg=Palette.GREEN if on else Palette.GREEN_DK))
        self._bind_keys()
        self._scan_cameras()

    # ── Window icon ───────────────────────────────────────────────────────────

    def _load_icon(self):
        # The default icon applies to every window, Settings included.
        try:
            self.iconbitmap(default=str(LOGO_ICO))
        except tk.TclError:   # Tk reads .ico files only on Windows
            self._icon_ref = ImageTk.PhotoImage(Image.open(LOGO_PNG))
            self.iconphoto(True, self._icon_ref)

    # ── ttk styles ────────────────────────────────────────────────────────────

    def _init_styles(self):
        P = Palette
        # "clam" is the built-in theme that honours custom colours on Windows.
        style = ttk.Style(self)
        style.theme_use("clam")
        style.configure(
            "Dark.TCombobox",
            fieldbackground=P.CARD_BG, background=P.CARD_BG,
            foreground=P.FG, arrowcolor=P.FG_MID,
            bordercolor=P.SEP, lightcolor=P.CARD_BG,
            darkcolor=P.CARD_BG, padding=(8, 5),
        )
        style.map(
            "Dark.TCombobox",
            fieldbackground=[("readonly", P.CARD_BG),
                             ("disabled", P.PANEL)],
            foreground=[("disabled", P.FG_DIM), ("readonly", P.FG)],
            selectbackground=[("readonly", P.CARD_BG)],
            selectforeground=[("readonly", P.FG)],
            bordercolor=[("focus", P.ACCENT)],
            arrowcolor=[("disabled", P.FG_DIM)],
        )
        style.configure("TScale", background=P.ACCENT,
                        troughcolor=P.CARD_BG, bordercolor=P.SEP,
                        lightcolor=P.ACCENT, darkcolor=P.ACCENT_DK)
        style.configure("Dark.TNotebook", background=P.PANEL,
                        borderwidth=0, bordercolor=P.SEP,
                        lightcolor=P.PANEL, darkcolor=P.PANEL,
                        tabmargins=(0, 0, 0, 0))
        style.configure("Dark.TNotebook.Tab", background=P.CARD_BG,
                        foreground=P.FG_MID, padding=(16, 6),
                        font=(FONT, 9, "bold"), bordercolor=P.SEP,
                        lightcolor=P.CARD_BG, darkcolor=P.CARD_BG)
        style.map("Dark.TNotebook.Tab",
                  background=[("selected", P.PANEL),
                              ("active", P.SEP)],
                  foreground=[("selected", P.ACCENT),
                              ("active", P.FG)],
                  lightcolor=[("selected", P.ACCENT)],
                  expand=[("selected", (0, 0, 0, 0))])
        style.configure("Vertical.TScrollbar", background=P.SEP,
                        troughcolor=P.CARD_BG, bordercolor=P.CARD_BG,
                        arrowcolor=P.FG_MID, lightcolor=P.SEP,
                        darkcolor=P.SEP, gripcount=0)
        style.map("Vertical.TScrollbar",
                  background=[("pressed", P.ACCENT_DK),
                              ("active", P.FG_DIM), ("!active", P.SEP)])
        # The dropdown list is a plain Tk listbox, styled through the option db.
        self.option_add("*TCombobox*Listbox.background", P.CARD_BG)
        self.option_add("*TCombobox*Listbox.foreground", P.FG)
        self.option_add("*TCombobox*Listbox.selectBackground", P.ACCENT)
        self.option_add("*TCombobox*Listbox.selectForeground", P.ON_ACCENT)
        self.option_add("*TCombobox*Listbox.font", (FONT, 9))

    # ── Keyboard shortcuts ────────────────────────────────────────────────────

    def _bind_keys(self):
        self.bind("<Escape>", lambda _: self._exit_fullscreen())
        try:
            self._apply_keys()
        except tk.TclError:          # a saved key Tk doesn't know
            self._keys = dict(DEFAULT_KEYS)
            self._apply_keys()

    def _key_actions(self) -> dict:
        # Each shortcut presses its button; invoke() does nothing while the
        # button is disabled. The Start key only starts and the Stop key only
        # stops, both through the Start/Stop button.
        def running():
            return self._controller.is_running
        return {
            "start":      lambda: running() or self._btn_power.invoke(),
            "stop":       lambda: running() and self._btn_power.invoke(),
            "shot":       self._btn_shot.invoke,
            "replay":     self._btn_replay.invoke,
            "continue":   self._btn_continue.invoke,
            "talk":       self._on_mic,
            "fullscreen": self._toggle_fullscreen,
        }

    def _apply_keys(self):
        """(Re)bind every shortcut to self._keys; takes effect at once."""
        for seq in self._bound_keys:
            self.unbind(seq)
        self._bound_keys = []
        actions = self._key_actions()
        for action, key in self._keys.items():
            # Bind both cases of a letter so Caps Lock doesn't matter.
            # "<KeyPress-1>", not "<1>", which would mean mouse button 1.
            for k in {key, key.upper()} if len(key) == 1 else {key}:
                seq = f"<KeyPress-{k}>"
                self.bind(seq, lambda e, f=actions[action]:
                          self._on_shortcut(e, f))
                self._bound_keys.append(seq)
        self._sv_keys.set("Keys:   " + "    ".join(
            f"{key_name(self._keys[a])} = {n}" for a, n, _ in SHORTCUTS))
        for action, btn in self._key_buttons.items():
            btn.config(text=key_name(self._keys[action]))

    def _on_shortcut(self, event, action):
        # Letters typed into the chat box are text, not shortcuts.
        if event.widget is not self._chat_entry:
            action()

    def _toggle_fullscreen(self):
        self._is_fullscreen = not self._is_fullscreen
        self.attributes("-fullscreen", self._is_fullscreen)

    def _exit_fullscreen(self):
        if self._is_fullscreen:
            self._is_fullscreen = False
            self.attributes("-fullscreen", False)

    # ── UI construction ───────────────────────────────────────────────────────
    # Status bar must be packed BOTTOM before the expandable main area.

    def _build_ui(self):
        self._build_header()
        self._build_status_bar()
        self._build_main_area()
        self._show_model()

    # ── Header ────────────────────────────────────────────────────────────────
    # No fixed heights: rows size to their text, so nothing is clipped when
    # Windows display scaling is above 100 %.

    def _build_header(self):
        P = Palette
        S2, S3, S4 = self.S2, self.S3, self.S4
        hdr = tk.Frame(self, bg=P.HEADER)
        hdr.pack(fill=tk.X, side=tk.TOP)

        # Accent line at bottom of header
        tk.Frame(hdr, bg=P.ACCENT, height=2).pack(side=tk.BOTTOM, fill=tk.X)

        inner = tk.Frame(hdr, bg=P.HEADER)
        inner.pack(fill=tk.BOTH, expand=True, padx=S4, pady=S2)

        # Logo image
        raw = Image.open(LOGO_PNG).resize((42, 42), Image.LANCZOS)
        self._hdr_logo = ImageTk.PhotoImage(raw)
        tk.Label(inner, image=self._hdr_logo,
                 bg=P.HEADER).pack(side=tk.LEFT, padx=(0, S3))

        # Brand name
        name_row = tk.Frame(inner, bg=P.HEADER)
        name_row.pack(side=tk.LEFT)
        tk.Label(name_row, text="HAWK", font=(FONT, 20, "bold"),
                 bg=P.HEADER, fg=P.FG).pack(side=tk.LEFT)
        tk.Label(name_row, text="SIGHT", font=(FONT, 20, "bold"),
                 bg=P.HEADER, fg=P.ACCENT).pack(side=tk.LEFT)

        # Right side: FPS counter + status badge + Settings
        right = tk.Frame(inner, bg=P.HEADER)
        right.pack(side=tk.RIGHT)

        # Middle: Start/Stop, Screenshot and Replay, centred in the space
        # that is left.
        tools = tk.Frame(inner, bg=P.HEADER)
        tools.pack(side=tk.LEFT, expand=True)
        pill = dict(parent_bg=P.HEADER, bg=P.CARD_BG, fg=P.FG,
                    hover_bg=P.ACCENT, hover_fg=P.ON_ACCENT,
                    off_bg=P.PANEL, off_fg=Palette.OFF_FG,
                    font=(FONT, 10, "bold"), padx=18, pady=8)
        self._btn_power = PillButton(
            tools, self.POWER_START, self._on_power,
            fit=(self.POWER_STOP, self.POWER_LOADING), **pill)
        self._btn_power.pack(side=tk.LEFT, padx=(0, S3))
        self._set_power_look(running=False)
        self._btn_shot = PillButton(tools, "◉  Screenshot",
                                    self._on_snapshot, **pill)
        self._btn_shot.pack(side=tk.LEFT, padx=(0, S3))
        self._btn_replay = PillButton(
            tools, replay_text(self._replay.seconds), self._on_replay,
            fit=(replay_text(REPLAY_MAX),), **pill)
        self._btn_replay.pack(side=tk.LEFT)
        self._btn_shot.set_enabled(False)
        self._btn_replay.set_enabled(False)

        self._btn_settings = PillButton(right, "⚙", self._open_settings,
                                        **dict(pill, font=(FONT, 13), padx=10, pady=4))
        self._btn_settings.pack(side=tk.RIGHT, padx=(S4 * 2, 0))
        self._build_settings_window()

        fps_blk = tk.Frame(right, bg=P.HEADER)
        fps_blk.pack(side=tk.LEFT, padx=(0, S4 * 2))
        tk.Label(fps_blk, text="FPS", font=(FONT, 8, "bold"),
                 bg=P.HEADER, fg=P.FG_DIM).pack()
        self._sv_fps = tk.StringVar(value="—")
        tk.Label(fps_blk, textvariable=self._sv_fps,
                 font=(MONO, 15, "bold"),
                 bg=P.HEADER, fg=P.FG_MID).pack()

        badge_blk = tk.Frame(right, bg=P.HEADER)
        badge_blk.pack(side=tk.LEFT)
        tk.Label(badge_blk, text="CAMERA", font=(FONT, 8, "bold"),
                 bg=P.HEADER, fg=P.FG_DIM).pack()
        self._badge = tk.Label(badge_blk, text="● OFF",
                               font=(FONT, 11, "bold"),
                               bg=P.HEADER, fg=P.RED)
        self._badge.pack()

    # ── Status bar ────────────────────────────────────────────────────────────

    def _build_status_bar(self):
        P = Palette
        S1, S4 = self.S1, self.S4
        bar = tk.Frame(self, bg=P.HEADER)
        bar.pack(fill=tk.X, side=tk.BOTTOM)

        tk.Frame(bar, bg=P.SEP, height=1).pack(side=tk.TOP, fill=tk.X)

        self._sv_status = tk.StringVar(value="Ready")
        tk.Label(bar, textvariable=self._sv_status,
                 font=(FONT, 9, "bold"),
                 bg=P.HEADER, fg=P.FG).pack(
            side=tk.LEFT, padx=(S4, 0), pady=S1
        )

        self._sv_keys = tk.StringVar()   # filled in by _apply_keys
        tk.Label(bar, textvariable=self._sv_keys,
                 font=(FONT, 9), bg=P.HEADER,
                 fg=P.FG_DIM).pack(side=tk.LEFT, padx=S4 * 2)

        self._sv_footer = tk.StringVar()
        tk.Label(bar, textvariable=self._sv_footer,
                 font=(FONT, 9), bg=P.HEADER,
                 fg=P.FG_DIM).pack(side=tk.RIGHT, padx=S4)

    # ── Main area (video + sidebar) ───────────────────────────────────────────

    def _build_main_area(self):
        main = tk.Frame(self, bg=Palette.BG)
        main.pack(fill=tk.BOTH, expand=True, padx=self.S3, pady=self.S3)

        # Sidebar first (RIGHT), then video fills remaining LEFT space
        self._build_sidebar(main)
        self._build_video_panel(main)

    # ── Video panel ───────────────────────────────────────────────────────────

    def _build_video_panel(self, parent):
        outer = tk.Frame(parent, bg=Palette.BG)
        outer.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, padx=(0, self.S3))

        self._border = tk.Frame(outer, bg=Palette.ACCENT)
        self._border.pack(fill=tk.BOTH, expand=True)

        self._canvas = tk.Canvas(
            self._border, bg=Palette.VIDEO_BG, highlightthickness=0
        )
        self._canvas.pack(fill=tk.BOTH, expand=True, padx=2, pady=2)
        # Also draws the "Ready!" placeholder once the canvas has a size.
        self._canvas.bind("<Configure>", self._on_canvas_resize)
        # Clicking the video leaves the chat box, so shortcuts work again.
        self._canvas.bind("<Button-1>", lambda _: self.focus_set())

    # ── Sidebar ───────────────────────────────────────────────────────────────
    # Screenshot preview, detection light, then the log, which takes whatever
    # height is left.

    def _build_sidebar(self, parent):
        sb = tk.Frame(parent, bg=Palette.PANEL, width=self.SIDEBAR_W)
        sb.pack(side=tk.RIGHT, fill=tk.Y)
        sb.pack_propagate(False)

        self._build_shot_preview(sb)
        self._build_indicator(sb)
        self._build_sanad_chat(sb)
        self._build_log(sb)

    # ── Detection light ───────────────────────────────────────────────────────
    # One small row: a light that blinks red while a cylinder is spotted,
    # and how sure the detector is about it.

    def _build_indicator(self, parent):
        P = Palette
        S2, S3 = self.S2, self.S3
        box = tk.Frame(parent, bg=P.CARD_BG)
        box.pack(fill=tk.X, padx=S3, pady=(S3, 0))
        row = tk.Frame(box, bg=P.CARD_BG)
        row.pack(fill=tk.X, padx=S3, pady=S2)

        self._light = tk.Canvas(row, width=18, height=18, bg=P.CARD_BG,
                                highlightthickness=0)
        self._light_dot = self._light.create_oval(
            2, 2, 16, 16, fill=P.LIGHT_OFF, outline="")
        self._light.pack(side=tk.LEFT)

        tk.Label(row, text="How sure", font=(FONT, 10, "bold"),
                 bg=P.CARD_BG, fg=P.FG_MID).pack(side=tk.LEFT,
                                                padx=(S2, 0))
        self._sv_best = tk.StringVar(value="—")
        tk.Label(row, textvariable=self._sv_best, font=(MONO, 14, "bold"),
                 bg=P.CARD_BG, fg=P.FG).pack(side=tk.RIGHT)

    @property
    def light_color(self) -> str:
        return self._light.itemcget(self._light_dot, "fill")

    # ── Sanad chat panel ──────────────────────────────────────────────────────

    def _build_sanad_chat(self, parent):
        P = Palette
        S1, S2, S3 = self.S1, self.S2, self.S3

        # Container
        chat_frame = tk.Frame(parent, bg=P.PANEL)
        chat_frame.pack(fill=tk.BOTH, expand=True, padx=S3, pady=(S3, 0))

        # Header
        hdr = tk.Frame(chat_frame, bg=P.PANEL)
        hdr.pack(fill=tk.X, pady=(0, S2))
        tk.Label(hdr, text="سند  Sanad", font=(FONT, 11, "bold"),
                 bg=P.PANEL, fg=P.SANAD).pack(side=tk.LEFT)
        self._btn_voice = tk.Button(
            hdr, font=(FONT, 8), bg=P.PANEL, fg=P.FG_MID,
            activebackground=P.SEP, activeforeground=P.FG,
            relief=tk.FLAT, bd=0, cursor="hand2", padx=S1,
            command=self._toggle_voice)
        self._btn_voice.pack(side=tk.RIGHT)

        # Chat display. The text and scrollbar must be children of chat_inner:
        # as siblings created before it, they end up hidden behind it.
        chat_inner = tk.Frame(chat_frame, bg=P.CARD_BG)
        chat_inner.pack(fill=tk.BOTH, expand=True)
        self._chat_display = ChatView(chat_inner, bg=P.CARD_BG, width=10,
                                      height=150)
        chat_sb = ttk.Scrollbar(chat_inner, orient=tk.VERTICAL,
                                command=self._chat_display.yview)
        self._chat_display.configure(yscrollcommand=chat_sb.set)

        chat_sb.pack(side=tk.RIGHT, fill=tk.Y)
        self._chat_display.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)

        # Quick action buttons
        btn_row = tk.Frame(chat_frame, bg=P.PANEL)
        btn_row.pack(fill=tk.X, pady=(S1, 0))

        qbtn_style = dict(font=(FONT, 8, "bold"), relief=tk.FLAT, bd=0,
                          cursor="hand2", padx=S2, pady=2)

        tk.Button(btn_row, text="🔍 Scan", bg=P.ACTION, fg=P.ON_ACTION,
                  activebackground=P.ACTION_LT, activeforeground=P.ON_ACTION,
                  command=lambda: self._sanad_send("scan for cylinders", instant=True),
                  **qbtn_style).pack(side=tk.LEFT, padx=(0, S1))
        tk.Button(btn_row, text="📊 Status", bg=Palette.BTN, fg=P.FG_MID,
                  activebackground=P.SEP, activeforeground=P.FG,
                  command=lambda: self._sanad_send("status", instant=True),
                  **qbtn_style).pack(side=tk.LEFT, padx=(0, S1))
        tk.Button(btn_row, text="❓ Help", bg=Palette.BTN, fg=P.FG_MID,
                  activebackground=P.SEP, activeforeground=P.FG,
                  command=lambda: self._sanad_send("help", instant=True),
                  **qbtn_style).pack(side=tk.LEFT)

        # Text input
        input_row = tk.Frame(chat_frame, bg=P.PANEL)
        input_row.pack(fill=tk.X, pady=(S1, 0))

        self._chat_entry = tk.Entry(
            input_row, bg=P.CARD_BG, fg=P.FG,
            font=(FONT, 9), relief=tk.FLAT, bd=0,
            insertbackground=P.SANAD,
            selectbackground=Palette.SELECT,
        )
        self._chat_entry.pack(side=tk.LEFT, fill=tk.X, expand=True,
                              ipady=4, padx=(0, S1))
        self._chat_entry.insert(0, "Ask Sanad…")
        self._chat_entry.config(fg=P.FG_DIM)
        self._chat_entry.bind("<FocusIn>", self._chat_focus_in)
        self._chat_entry.bind("<FocusOut>", self._chat_focus_out)
        self._chat_entry.bind("<Return>", self._chat_on_enter)

        send_btn = tk.Button(
            input_row, text="▶", font=(FONT, 10, "bold"),
            bg=P.ACTION, fg=P.ON_ACTION,
            activebackground=P.ACTION_LT, activeforeground=P.ON_ACTION,
            relief=tk.FLAT, bd=0, cursor="hand2", padx=6, pady=2,
            command=self._chat_on_send,
        )
        send_btn.pack(side=tk.RIGHT)
        self._btn_mic = tk.Button(
            input_row, font=(FONT, 10, "bold"), relief=tk.FLAT, bd=0,
            cursor="hand2", padx=6, pady=2, command=self._on_mic)
        self._btn_mic.pack(side=tk.RIGHT, padx=(0, S1))

        # Initialize the agent
        self._sanad = SanadAppAgent()
        self._sanad_ready = False
        self._sanad_busy = False
        self._ui_jobs = queue.Queue()   # work for the UI from other threads
        self._run_ui_jobs()

        # Voice: questions asked aloud are answered aloud, unless muted.
        self._ears, self._mouth = Ears(), Mouth()
        self._listening = False
        self._muted = False
        self._last_voice_problem = ""
        self._show_voice_state()

        # Show welcome message
        self._chat_add("sanad", "Hello! I'm Sanad (سند), your AI companion. "
                       "Ask me anything, or tell me to start the camera.")

    def _sanad_attach_controller(self):
        """Wire Sanad to the running SystemController (called after start)."""
        if not self._sanad_ready:
            self._sanad.attach(self._controller)
            self._sanad_ready = True

    def _chat_focus_in(self, _event):
        if self._chat_entry.get() == "Ask Sanad…":
            self._chat_entry.delete(0, tk.END)
            self._chat_entry.config(fg=Palette.FG)

    def _chat_focus_out(self, _event):
        if not self._chat_entry.get().strip():
            self._chat_entry.delete(0, tk.END)
            self._chat_entry.insert(0, "Ask Sanad…")
            self._chat_entry.config(fg=Palette.FG_DIM)

    def _chat_on_enter(self, _event):
        self._chat_on_send()

    def _chat_on_send(self):
        text = self._chat_entry.get().strip()
        if not text or text == "Ask Sanad…":
            return
        if self._sanad_busy or self._listening:   # keep the text for later
            return
        self._chat_entry.delete(0, tk.END)
        self._sanad_send(text)

    def _sanad_send(self, text: str, instant: bool = False,
                    aloud: bool = False):
        """Send a message to Sanad and display the response."""
        if self._sanad_busy and not instant:
            return
        self._sanad_attach_controller()
        self._sanad.basic_detector = self._choice.downloadable
        self._chat_add("user", text)
        if instant:     # quick buttons: exact detector facts, no AI, no wait
            self._chat_add("sanad", self._sanad.process(text))
            return
        self._sanad_busy = True
        self._chat_add("sanad", "Thinking…", mark=True)

        # The AI model takes seconds, so it runs on its own thread. That
        # thread must not touch Tk: it puts work in _ui_jobs instead.
        def work():
            try:
                reply = self._sanad.answer(
                    text, facts=lambda: self._on_ui_thread(self._sanad_facts),
                    press=lambda name: self._on_ui_thread(
                        lambda: self._sanad_press(name)))
            except Exception as exc:
                reply = f"Something went wrong: {exc}"
            self._ui_jobs.put(lambda: self._sanad_reply(reply, aloud))
        threading.Thread(target=work, daemon=True).start()

    def _on_ui_thread(self, job):
        """Called from Sanad's thread: run job() on the UI thread, wait for
        the result."""
        done = queue.Queue()

        def run():
            try:
                done.put((job(), None))
            except Exception as exc:
                done.put((None, exc))
        self._ui_jobs.put(run)
        value, error = done.get(timeout=30)
        if error is not None:
            raise error
        return value

    def _run_ui_jobs(self):
        while not self._ui_jobs.empty():
            self._ui_jobs.get()()
        self.after(50, self._run_ui_jobs)

    def _sanad_reply(self, text: str, aloud: bool = False):
        self._sanad_busy = False
        self._chat_display.drop_temporary()
        self._chat_add("sanad", text)
        if aloud and not self._muted:
            self._mouth.say(text, on_problem=lambda why: self._ui_jobs.put(
                lambda: self._speaking_failed(why)))

    # ── Talking to Sanad ──────────────────────────────────────────────────────

    def _show_voice_state(self):
        P = Palette
        if self._listening:
            look = dict(text="■", bg=P.RED, fg="white",
                        activebackground=P.RED_DK, activeforeground="white")
        else:
            look = dict(text="🎤", bg=P.ACTION, fg=P.ON_ACTION,
                        activebackground=P.ACTION_LT,
                        activeforeground=P.ON_ACTION)
        self._btn_mic.config(**look)
        self._btn_voice.config(text="🔇 Voice off" if self._muted
                               else "🔊 Voice on")

    def _toggle_voice(self):
        self._muted = not self._muted
        if self._muted:
            self._mouth.stop()
        self._show_voice_state()

    def _on_mic(self):
        """Start listening; pressed again, answer what was said so far."""
        if self._listening:
            self._ears.finish()
            return
        if self._sanad_busy:
            return
        self._mouth.stop()          # or the microphone would hear Sanad
        self._listening = True
        self._show_voice_state()
        self._chat_add("user", "Opening the microphone…", mark=True)
        words = {"listening": "Listening… speak now",
                 "writing": "Writing what you said…"}

        def on_state(state):
            self._ui_jobs.put(lambda: self._show_listening(words[state]))

        def work():
            try:
                text, problem = self._ears.listen(on_state), ""
            except VoiceUnavailable as exc:
                text, problem = "", str(exc)
            except Exception as exc:
                text, problem = "", f"Voice stopped working: {exc}"
            self._ui_jobs.put(lambda: self._heard(text, problem))
        threading.Thread(target=work, daemon=True).start()

    def _show_listening(self, words: str):
        self._chat_display.drop_temporary()
        self._chat_add("user", words, mark=True)

    def _heard(self, text: str, problem: str):
        self._listening = False
        self._show_voice_state()
        self._chat_display.drop_temporary()
        if problem:
            self._chat_add("sanad", problem)
        elif text:
            self._sanad_send(text, aloud=True)
        else:
            self._chat_add("sanad", "I didn't hear anything. Press 🎤 and "
                                    "try again, a little closer to the mic.")

    def _speaking_failed(self, why: str):
        # Shown once: the same problem would follow every answer.
        if why != self._last_voice_problem:
            self._last_voice_problem = why
            self._chat_add("sanad", why)

    def _sanad_facts(self) -> str:
        """What Sanad is allowed to know, taken from the live app."""
        if self._starting:
            camera = "starting, no detections yet"
        elif self._controller.is_running:
            camera = "on"
        else:
            camera = "off, so nothing is being detected"
        lines = [f"Time: {datetime.now():%H:%M}", f"Camera: {camera}"]
        if self._controller.is_running:
            count, conf = self._sanad.latest
            lines.append(f"Gas cylinders spotted in view: {count}")
            if count:
                lines.append(f"Highest confidence: {conf:.0%}")
        lines.append(f"Alert threshold: {self._sv_conf.get():.0%}")
        if self._choice.downloadable:
            lines.append("Detector: BASIC model that really spots bottles, not "
                         "gas cylinders. Mention this when reporting results.")
        else:
            lines.append("Detector: custom gas cylinder model")
        return "\n".join(lines)

    def _sanad_press(self, name: str) -> str:
        """Press a button for Sanad and say truthfully what happened."""
        if name == "start_camera":
            if self._controller.is_running:
                result = "The camera is already on."
            else:
                self._on_start()
                result = ("The camera is starting; no results yet."
                          if self._starting else "The camera could not start yet.")
        elif name == "stop_camera":
            if self._controller.is_running:
                self._on_stop()
                result = "The camera is now off."
            else:
                result = "The camera is not running."
        elif name == "take_screenshot":
            if not self._controller.is_running or self._last_frame is None:
                result = "No screenshot: the camera is not showing a picture."
            else:
                before = self._shot_path
                self._on_snapshot()
                result = ("Screenshot saved." if self._shot_path != before
                          else "The screenshot could not be saved.")
        else:
            result = "Not done: unknown button."
        self._sanad.record_action(name, result)
        return result

    def _chat_add(self, role: str, text: str, mark: bool = False):
        """Show a message; mark=True is removed when Sanad's reply arrives."""
        self._chat_display.add(role, text, temporary=mark)

    # ── Start / Stop button ───────────────────────────────────────────────────
    # One toggle in the top bar: green Start while the camera is off, red Stop
    # while it is on, greyed-out "Loading…" while the detector gets ready.

    POWER_START, POWER_STOP, POWER_LOADING = "▶  Start", "■  Stop", "Loading…"

    def _set_power_look(self, running: bool):
        P = Palette
        if running:
            look = (self.POWER_STOP, P.RED, P.RED_DK, "white")
        else:
            look = (self.POWER_START, P.GREEN, P.GREEN_DK, P.ON_GREEN)
        text, bg, hover_bg, fg = look
        self._btn_power.set_look(text, bg=bg, fg=fg, hover_bg=hover_bg)
        self._btn_power.set_enabled(True)

    def _on_power(self):
        if self._controller.is_running:
            self._on_stop()
        else:
            self._on_start()

    # ── Settings window ───────────────────────────────────────────────────────
    # Built once and hidden; ⚙ shows it and Close hides it, so there is only
    # ever one copy and the controls keep working while it is closed.

    def _build_settings_window(self):
        P = Palette
        S1, S2, S3, S4 = self.S1, self.S2, self.S3, self.S4
        bg = P.PANEL
        win = tk.Toplevel(self, bg=bg)
        win.withdraw()
        win.title("Settings")
        win.resizable(False, False)
        win.transient(self)          # stays above the main window
        win.protocol("WM_DELETE_WINDOW", self._close_settings)
        self._settings = win
        win.bind("<KeyPress>", self._on_capture_key)

        nb = ttk.Notebook(win, style="Dark.TNotebook")
        nb.pack(fill=tk.BOTH, expand=True, padx=S4, pady=(S3, 0))
        nb.bind("<<NotebookTabChanged>>", lambda _: self._cancel_capture())
        self._settings_tabs = nb
        body = tk.Frame(nb, bg=bg)
        nb.add(body, text="General", padding=S4)

        def row(r, text):
            tk.Label(body, text=text, font=(FONT, 9), bg=bg, fg=P.FG_MID,
                     anchor=tk.W).grid(row=r, column=0, sticky=tk.W,
                                       padx=(0, S4), pady=S2)
            cell = tk.Frame(body, bg=bg)
            cell.grid(row=r, column=1, sticky=tk.W, pady=S2)
            return cell

        # Detection model dropdown
        cell = row(0, "What to look for")
        self._sv_model = tk.StringVar()
        self._cmb_model = ttk.Combobox(
            cell, textvariable=self._sv_model, state="readonly", width=28,
            values=[m.label for m in self._models],
            style="Dark.TCombobox", font=(FONT, 9),
        )
        self._cmb_model.pack(side=tk.LEFT)
        self._cmb_model.bind("<<ComboboxSelected>>", self._on_model_selected)

        # Camera dropdown + rescan button
        cell = row(1, "Camera")
        self._sv_camera = tk.StringVar(value="Scanning for cameras…")
        self._cmb_camera = ttk.Combobox(
            cell, textvariable=self._sv_camera, state=tk.DISABLED, width=18,
            style="Dark.TCombobox", font=(FONT, 9),
        )
        self._cmb_camera.pack(side=tk.LEFT)
        self._cmb_camera.bind("<<ComboboxSelected>>", self._on_camera_selected)
        self._btn_rescan = tk.Button(
            cell, text="⟳ Find cameras", font=(FONT, 9),
            bg=P.CARD_BG, fg=P.FG,
            disabledforeground=P.FG_DIM,
            activebackground=P.SEP, activeforeground=P.ACCENT_LT,
            relief=tk.FLAT, bd=0, cursor="hand2", padx=S2,
            command=self._scan_cameras,
        )
        self._btn_rescan.pack(side=tk.LEFT, fill=tk.Y, padx=(S1, 0))

        # Confidence slider
        cell = row(2, "How sure before it alerts")
        self._sv_conf = tk.DoubleVar(value=DEFAULT_CONF)
        ttk.Scale(
            cell, from_=CONF_MIN, to=CONF_MAX, orient=tk.HORIZONTAL, length=160,
            variable=self._sv_conf, command=self._on_conf_change,
        ).pack(side=tk.LEFT)
        self._lbl_conf = tk.Label(cell, text=f"{DEFAULT_CONF:.0%}",
                                  font=(FONT, 9, "bold"),
                                  bg=bg, fg=P.ACCENT)
        self._lbl_conf.pack(side=tk.LEFT, padx=(S2, 0))

        # Replay time: − slider + and the value
        cell = row(3, "Replay time")
        step = dict(font=(FONT, 10, "bold"), width=2,
                    bg=P.CARD_BG, fg=P.FG, disabledforeground=P.FG_DIM,
                    activebackground=P.SEP, activeforeground=P.ACCENT_LT,
                    relief=tk.FLAT, bd=0, cursor="hand2")
        self._btn_replay_less = tk.Button(
            cell, text="−", command=lambda: self._step_replay(-1), **step)
        self._btn_replay_less.pack(side=tk.LEFT, fill=tk.Y, padx=(0, S1))
        self._sv_replay = tk.DoubleVar(value=self._replay.seconds)
        ttk.Scale(
            cell, from_=REPLAY_MIN, to=REPLAY_MAX, orient=tk.HORIZONTAL,
            length=120, variable=self._sv_replay,
            command=lambda _: self._set_replay_seconds(self._sv_replay.get()),
        ).pack(side=tk.LEFT)
        self._btn_replay_more = tk.Button(
            cell, text="+", command=lambda: self._step_replay(1), **step)
        self._btn_replay_more.pack(side=tk.LEFT, fill=tk.Y, padx=(S1, 0))
        self._lbl_replay = tk.Label(cell, font=(FONT, 9, "bold"),
                                    bg=bg, fg=P.ACCENT)
        self._lbl_replay.pack(side=tk.LEFT, padx=(S2, 0))
        self._set_replay_seconds(self._replay.seconds)

        self._build_controls_tab(nb)

        # Close
        foot = tk.Frame(win, bg=bg)
        foot.pack(fill=tk.X, padx=S4, pady=S3)
        self._btn_settings_close = PillButton(
            foot, "Close", self._close_settings, parent_bg=bg,
            bg=P.CARD_BG, fg=P.FG, hover_bg=P.ACCENT,
            hover_fg=P.ON_ACCENT, off_bg=P.PANEL, off_fg=Palette.OFF_FG)
        self._btn_settings_close.pack(side=tk.RIGHT)

    @property
    def settings_open(self) -> bool:
        return self._settings.state() != "withdrawn"

    def _open_settings(self):
        win = self._settings
        if not self.settings_open:
            # Centre it under the top bar of the main window.
            win.update_idletasks()
            x = self.winfo_rootx() + (self.winfo_width() - win.winfo_reqwidth()) // 2
            y = self.winfo_rooty() + 90
            win.geometry(f"+{max(x, 0)}+{max(y, 0)}")
            win.deiconify()
        win.lift()
        win.focus_set()

    def _close_settings(self):
        self._cancel_capture()
        self._settings.withdraw()

    def _save_prefs(self):
        try:
            save_settings(self._prefs)
        except OSError as exc:
            self._log_write(f"⚠  Could not save settings: {exc}", "warn")

    # ── Controls tab (keyboard shortcuts) ─────────────────────────────────────

    def _build_controls_tab(self, nb):
        P = Palette
        S1, S2, S4 = self.S1, self.S2, self.S4
        bg = P.PANEL
        tab = tk.Frame(nb, bg=bg)
        nb.add(tab, text="Controls", padding=S4)
        tab.columnconfigure(1, weight=1)

        tk.Label(tab, text="Click a key, then press the new one. Esc cancels.",
                 font=(FONT, 9), bg=bg, fg=P.FG_DIM).grid(
            row=0, column=0, columnspan=2, sticky=tk.W, pady=(0, S2))

        key_look = dict(font=(FONT, 9, "bold"), width=14, bg=P.CARD_BG,
                        fg=P.FG, activebackground=P.SEP,
                        activeforeground=P.ACCENT_LT, relief=tk.FLAT,
                        bd=0, cursor="hand2")
        self._key_buttons: dict[str, tk.Button] = {}
        for r, (action, name, _) in enumerate(SHORTCUTS, start=1):
            tk.Label(tab, text=name, font=(FONT, 9), bg=bg,
                     fg=P.FG_MID).grid(row=r, column=0, sticky=tk.W,
                                       padx=(0, S4), pady=S1)
            btn = tk.Button(tab, text=key_name(self._keys[action]),
                            command=lambda a=action: self._start_capture(a),
                            **key_look)
            btn.grid(row=r, column=1, sticky=tk.E, pady=S1, ipady=2)
            self._key_buttons[action] = btn

        r = len(SHORTCUTS) + 1
        tk.Label(tab, text="Exit full screen", font=(FONT, 9), bg=bg,
                 fg=P.FG_MID).grid(row=r, column=0, sticky=tk.W, pady=S1)
        tk.Label(tab, text="Esc (fixed)", font=(FONT, 9), width=14,
                 bg=bg, fg=P.FG_DIM).grid(row=r, column=1, sticky=tk.E,
                                          pady=S1)

        self._lbl_key_msg = tk.Label(tab, text="", font=(FONT, 9), bg=bg,
                                     fg=P.FG_MID, anchor=tk.W,
                                     justify=tk.LEFT, wraplength=330)
        self._lbl_key_msg.grid(row=r + 1, column=0, columnspan=2,
                               sticky=tk.W, pady=(S2, 0))
        self._btn_keys_reset = tk.Button(
            tab, text="Reset to defaults", font=(FONT, 9),
            bg=P.CARD_BG, fg=P.FG,
            activebackground=P.SEP, activeforeground=P.ACCENT_LT,
            relief=tk.FLAT, bd=0, cursor="hand2", padx=S2,
            command=self._reset_keys)
        self._btn_keys_reset.grid(row=r + 2, column=0, sticky=tk.W,
                                  pady=(S2, 0), ipady=2)

    def _key_message(self, text: str, warn: bool = False):
        self._lbl_key_msg.config(text=text,
                                 fg=Palette.WARN if warn else Palette.FG_MID)

    def _start_capture(self, action: str):
        self._cancel_capture()
        self._capturing = action
        self._key_buttons[action].config(text="Press a key…",
                                         fg=Palette.ACCENT_LT)
        self._key_message("")
        self._settings.focus_force()   # the next key goes to this window

    def _cancel_capture(self):
        action, self._capturing = self._capturing, None
        if action:
            self._key_buttons[action].config(
                text=key_name(self._keys[action]), fg=Palette.FG)

    def _on_capture_key(self, event):
        action = self._capturing
        if action is None:
            return None
        if event.keysym in IGNORED_KEYS:
            return "break"             # Shift, Ctrl, …: keep waiting
        self._cancel_capture()
        if event.keysym == "Escape":
            return "break"
        key  = norm_key(event.keysym)
        name = SHORTCUT_NAMES[action]
        other = next((a for a, k in self._keys.items()
                      if k == key and a != action), None)
        if other:
            self._key_message(f"⚠  {key_name(key)} is already used for "
                              f"{SHORTCUT_NAMES[other]}. Not changed.",
                              warn=True)
            return "break"
        old, self._keys[action] = self._keys[action], key
        try:
            self._apply_keys()
        except tk.TclError:            # a keysym Tk can't bind
            self._keys[action] = old
            self._apply_keys()
            self._key_message(f"⚠  {key_name(key)} can't be used as a "
                              "shortcut. Not changed.", warn=True)
            return "break"
        self._prefs["keys"] = dict(self._keys)
        self._save_prefs()
        self._key_message(f"{name} is now {key_name(key)}.")
        return "break"

    def _reset_keys(self):
        self._cancel_capture()
        self._keys = dict(DEFAULT_KEYS)
        self._apply_keys()
        self._prefs.pop("keys", None)
        self._save_prefs()
        self._key_message("Keys reset to defaults.")

    # ── Replay time ───────────────────────────────────────────────────────────

    def _step_replay(self, direction: int):
        self._set_replay_seconds(self._replay.seconds + direction * REPLAY_STEP)

    def _set_replay_seconds(self, value):
        """Snap to 5 s steps, update the controls, and on a change apply it
        to the replay at once and remember it for next time."""
        v = clean_replay_seconds(value)
        self._sv_replay.set(v)
        self._lbl_replay.config(text=f"{v} s")
        self._btn_replay_less.config(
            state=tk.NORMAL if v > REPLAY_MIN else tk.DISABLED)
        self._btn_replay_more.config(
            state=tk.NORMAL if v < REPLAY_MAX else tk.DISABLED)
        if v == self._replay.seconds:
            return
        self._replay.seconds = v
        self._btn_replay.set_look(replay_text(v))
        self._prefs["replay_seconds"] = v
        self._save_prefs()

    # ── Last screenshot preview ───────────────────────────────────────────────

    def _build_shot_preview(self, parent):
        self._shot_box = tk.Frame(parent, bg=Palette.PANEL)
        self._shot_box.pack(side=tk.BOTTOM, fill=tk.X,
                            padx=self.S3, pady=(0, self.S3))
        self._shot_path: Optional[Path] = None
        self._shot_photo: Optional[ImageTk.PhotoImage] = None
        self._shot_widgets_built = False

    def _show_last_shot(self, path: Path, frame: np.ndarray):
        P = Palette
        S1, S2 = self.S1, self.S2
        if not self._shot_widgets_built:
            head = tk.Frame(self._shot_box, bg=P.PANEL)
            head.pack(fill=tk.X, pady=(self.S3, S2))
            tk.Label(head, text="◉  Screenshot", font=(FONT, 11, "bold"),
                     bg=P.PANEL, fg=P.FG).pack(side=tk.LEFT)
            self._lbl_shot_time = tk.Label(head, font=(FONT, 9),
                                           bg=P.PANEL, fg=P.FG_DIM)
            self._lbl_shot_time.pack(side=tk.RIGHT, anchor=tk.S)
            # Thin orange frame around the picture; click to open it.
            ring = tk.Frame(self._shot_box, bg=P.ACCENT)
            ring.pack()
            self._lbl_shot = tk.Label(ring, bg=P.CARD_BG, bd=0,
                                      cursor="hand2")
            self._lbl_shot.pack(padx=2, pady=2)
            self._lbl_shot.bind("<Button-1>", lambda _: self._open_last_shot())
            tk.Label(self._shot_box, text="Click the picture to open it",
                     font=(FONT, 8), bg=P.PANEL,
                     fg=P.FG_DIM).pack(pady=(S1, 0))
            self._shot_widgets_built = True

        width = max(self.SIDEBAR_W - 2 * self.S3 - 4, 80)
        h, w = frame.shape[:2]
        thumb = cv2.resize(frame, (width, max(h * width // w, 1)),
                           interpolation=cv2.INTER_AREA)
        img = Image.fromarray(cv2.cvtColor(thumb, cv2.COLOR_BGR2RGB))
        self._shot_photo = ImageTk.PhotoImage(img)   # keep a reference
        self._lbl_shot.config(image=self._shot_photo)
        self._lbl_shot_time.config(text=datetime.now().strftime("%H:%M:%S"))
        self._shot_path = path

    def _open_last_shot(self):
        # os.startfile only exists on Windows (opens the Photos app).
        if self._shot_path and self._shot_path.exists() \
                and hasattr(os, "startfile"):
            os.startfile(self._shot_path)

    # ── Detection log ─────────────────────────────────────────────────────────

    def _build_log(self, parent):
        P = Palette
        S1, S2, S3 = self.S1, self.S2, self.S3

        # The log is hidden until "Show log" is clicked.
        bar = tk.Frame(parent, bg=P.PANEL)
        bar.pack(fill=tk.X, padx=S3, pady=(S3, 0))
        self._log_bar = bar

        # Shown under "Show log" only while a replay is playing.
        self._btn_continue = tk.Button(
            parent, text="▶   CONTINUE LIVE", font=(FONT, 12, "bold"),
            bg=P.GREEN, fg=P.ON_GREEN,
            activebackground=P.GREEN_DK, activeforeground=P.ON_GREEN,
            relief=tk.FLAT, bd=0, cursor="hand2",
            command=self._on_continue,
        )
        self._btn_log = tk.Button(
            bar, text="▸  Show log", font=(FONT, 9, "bold"), anchor=tk.W,
            bg=P.PANEL, fg=P.FG_MID,
            activebackground=P.PANEL, activeforeground=P.FG,
            relief=tk.FLAT, bd=0, cursor="hand2", padx=0,
            command=self._toggle_log,
        )
        self._btn_log.pack(side=tk.LEFT)
        self._btn_clear = tk.Button(
            bar, text="Clear", font=(FONT, 8),
            bg=P.PANEL, fg=P.FG_MID,
            activebackground=P.SEP, activeforeground=P.FG,
            relief=tk.FLAT, cursor="hand2", bd=0, padx=S1,
            command=self._clear_log,
        )

        self._log_frame = tk.Frame(parent, bg=P.PANEL)
        # height=4: ask for little, then expand into whatever space is left.
        self._log = tk.Text(
            self._log_frame, bg=P.CARD_BG, fg=P.FG, height=4,
            font=(MONO, 9), relief=tk.FLAT,
            wrap=tk.WORD, state=tk.DISABLED,
            padx=S2, pady=S1, spacing1=1, spacing3=1,
            insertbackground=P.ACCENT,
            selectbackground=Palette.SELECT,
        )
        self._log.tag_configure("detect", foreground=P.ACCENT_LT)
        self._log.tag_configure("clear",  foreground=P.FG_DIM)
        self._log.tag_configure("snap",   foreground=Palette.SNAP)
        self._log.tag_configure("warn",   foreground=P.WARN)
        self._log.tag_configure("div",    foreground=P.FG_DIM)

        sb = ttk.Scrollbar(self._log_frame, orient=tk.VERTICAL,
                           command=self._log.yview)
        self._log.configure(yscrollcommand=sb.set)
        sb.pack(side=tk.RIGHT, fill=tk.Y)
        self._log.pack(fill=tk.BOTH, expand=True)

    @property
    def log_visible(self) -> bool:
        return self._log_frame.winfo_manager() != ""

    def _toggle_log(self):
        if self.log_visible:
            self._log_frame.pack_forget()
            self._btn_clear.pack_forget()
            self._btn_log.config(text="▸  Show log")
        else:
            self._log_frame.pack(fill=tk.BOTH, expand=True,
                                 padx=self.S3, pady=(self.S2, self.S3))
            self._btn_clear.pack(side=tk.RIGHT)
            self._btn_log.config(text="▾  Hide log")
            self._log.see(tk.END)

    # ── Background work ───────────────────────────────────────────────────────

    def _in_background(self, work: Callable, done: Callable):
        """Run work() on a worker thread, then done(result) on the Tk thread.
        If work() raises, done() gets the exception as its result, so the UI
        never waits forever. Tk may only be touched from its own thread, so
        the worker just stores the result and the Tk thread checks for it
        every 100 ms."""
        box: list = []

        def run():
            try:
                box.append(work())
            except Exception as exc:
                box.append(exc)
        threading.Thread(target=run, daemon=True).start()

        def check():
            if box:
                done(box[0])
            else:
                self.after(100, check)
        self.after(100, check)

    # ── Starting and stopping the camera ──────────────────────────────────────

    def _on_start(self):
        if self._controller.is_running or self._starting:
            return
        if self._scanning:
            self._log_write("Still looking for cameras, try again in a moment.",
                            "div")
            return
        self._starting = True
        self._set_camera_controls()
        self._btn_power.set_look(self.POWER_LOADING)
        self._btn_power.set_enabled(False)
        self._cmb_model.config(state=tk.DISABLED)
        model = self._model
        downloading = not model.is_loaded and self._choice.needs_download
        if downloading:
            name = self._choice.path.name
            self._sv_status.set("Downloading the detector (first time only)…")
            self._log_write(f"◆ {name} not found, downloading it once "
                            "(about 6 MB)…", "div")
        else:
            self._sv_status.set("Getting ready…")

        video = VideoSource(self._camera)

        def load_and_start():
            """None when watching, else (what failed, exception or None)."""
            try:
                if not model.is_loaded:
                    model.load()
            except Exception as exc:
                return ("download" if downloading else "model"), exc
            return None if self._controller.start(video, model) else ("camera", None)

        def started(outcome):
            # An exception here can only come from opening the camera.
            if isinstance(outcome, Exception):
                outcome = ("camera", outcome)
            self._post_start(outcome)
        self._in_background(load_and_start, started)

    def _start_problem(self, what: str, exc) -> tuple[str, str, str]:
        """(status bar, log line, hint on the video area) for a failed start."""
        if what == "download":
            return ("Detector problem",
                    f"⚠  Could not download {self._choice.path.name}. Check "
                    f"the internet connection and press Start again. ({exc})",
                    "Check the internet connection, then press Start again.")
        if what == "model":
            return ("Detector problem", f"⚠  Could not load model: {exc}",
                    "Open ⚙ Settings and try the other choice under "
                    "“What to look for”.")
        log = (f"⚠  Could not open {camera_label(self._camera)}. Close other "
               "apps using it (Teams, Zoom, Camera), check Windows Settings › "
               "Privacy & security › Camera, then press Start again.")
        if self._none_found:
            # The scan saw no camera and the laptop fallback failed too:
            # Windows can't see any camera, so other apps aren't the cause.
            return ("No camera found", log,
                    "Plug in a camera, or turn on the laptop camera "
                    "(camera key or privacy shutter), then press "
                    "⟳ Find cameras in ⚙ Settings.")
        return ("Camera problem", log,
                "Close other apps that use the camera (Teams, Zoom), "
                "then press Start again.")

    def _post_start(self, failure: Optional[tuple]):
        self._starting = False
        self._set_camera_controls()
        if failure is None:
            self._set_power_look(running=True)
            self._sv_status.set("Watching")
            self._badge.config(text="● ON")
            self._badge_blink.start()
            self._replay.clear()
            self._btn_replay.set_enabled(False)
            self._btn_shot.set_enabled(True)
            self._reset_alert()
            self._last_log_count = -1
            self._last_log_time  = 0.0
            self._log_write(f"── session started · {camera_label(self._camera)} ──",
                            "div")
            self._sanad_attach_controller()
            self._sanad.set_camera_running(True)
            self._poll_id = self.after(30, self._poll_frames)
        else:
            status, log, hint = self._start_problem(*failure)
            self._set_power_look(running=False)
            self._cmb_model.config(state="readonly")
            self._sv_status.set(status)
            self._badge.config(text="● PROBLEM", fg=Palette.RED)
            self._log_write(log, "warn")
            self._show_idle(f"⚠  {status}", hint, Palette.WARN)

    def _on_stop(self):
        if self._poll_id:
            self.after_cancel(self._poll_id)
            self._poll_id = None
        self._badge_blink.stop()
        self._controller.stop()
        self._show_idle("Stopped", "Press Start to watch again.")
        self._set_power_look(running=False)
        self._btn_shot.set_enabled(False)
        self._cmb_model.config(state="readonly")
        self._sv_status.set("Stopped")
        self._sv_fps.set("—")
        self._sv_best.set("—")
        self._badge.config(text="● OFF", fg=Palette.RED)
        self._reset_alert()
        self._sanad.set_camera_running(False)
        self._log_write("── session ended ──", "div")
        self.title(APP_TITLE)

    # ── Replay ────────────────────────────────────────────────────────────────

    @property
    def replaying(self) -> bool:
        return self._replay_frames is not None

    def _on_replay(self):
        frames = self._replay.frames()
        if not frames:
            return
        if self._replay_id:
            self.after_cancel(self._replay_id)
        self._replay_frames = frames
        self._replay_i = 0
        self._btn_continue.pack(after=self._log_bar, fill=tk.X,
                                padx=self.S3, pady=(self.S3, 0),
                                ipady=self.S2)
        self._log_write(f"⏪ replaying the last {self._replay.duration:.0f} s",
                        "div")
        self._replay_step()

    def _replay_step(self):
        frames = self._replay_frames
        t, frame = frames[self._replay_i]
        length = frames[-1][0]
        self._display.render(replay_overlay(frame, t, length))
        self._replay_i += 1
        if self._replay_i < len(frames):
            # Same gap as when it was recorded (kept between 15 ms and 1 s).
            gap = min(max(frames[self._replay_i][0] - t, 0.015), 1.0)
        else:
            self._replay_i = 0   # loop until "Continue live"
            gap = 1.0
        self._replay_id = self.after(int(gap * 1000), self._replay_step)

    def _on_continue(self):
        if not self.replaying:
            return
        if self._replay_id:
            self.after_cancel(self._replay_id)
            self._replay_id = None
        self._replay_frames = None
        self._btn_continue.pack_forget()
        if self._controller.is_running:
            if self._last_frame is not None:
                self._display.render(self._last_frame)
        else:
            self._on_canvas_resize()

    # ── Screenshot and status messages ────────────────────────────────────────

    def _flash_status(self, text: str, ms: int = 3000):
        """Show `text` in the status bar for a moment, then go back."""
        if self._status_id is None:
            self._status_before = self._sv_status.get()
        else:
            self.after_cancel(self._status_id)
        self._sv_status.set(text)

        def restore():
            self._status_id = None
            if self._sv_status.get() == text:
                self._sv_status.set(self._status_before)
        self._status_id = self.after(ms, restore)

    def _on_snapshot(self):
        if self._last_frame is None:
            return
        SNAP_DIR.mkdir(exist_ok=True)
        ts   = datetime.now().strftime("%Y%m%d_%H%M%S_%f")[:-3]  # to the ms
        path = SNAP_DIR / f"snap_{ts}.jpg"
        n = 1
        while path.exists():   # two snapshots in the same millisecond
            path = SNAP_DIR / f"snap_{ts}_{n}.jpg"
            n += 1
        if cv2.imwrite(str(path), self._last_frame):
            self._log_write(f"◎ {path.name}  saved", "snap")
            self._show_last_shot(path, self._last_frame)
            self._flash_status(f"◉  Screenshot saved in the snapshots folder ({path.name})")
        else:
            self._log_write(f"⚠  Could not save {path.name}", "warn")
            self._flash_status("⚠  Could not save the screenshot")

    # ── Model and confidence ──────────────────────────────────────────────────

    def _on_model_selected(self, _=None):
        choice = next((m for m in self._models
                       if m.label == self._sv_model.get()), None)
        # The dropdown is locked while the camera is on or starting.
        if choice is not None and choice != self._choice:
            self._choice = choice
            self._model  = DetectionModel(choice.path, conf=self._sv_conf.get())
            self._log_write(f"◆ model switched → {choice.label}", "div")
        self._show_model()
        self._cmb_model.selection_clear()

    def _show_model(self):
        self._sv_model.set(self._choice.label)
        self._sv_footer.set(f"{self._choice.label} · HawkSight v2.0 · CIS 4913")

    def _on_conf_change(self, _=None):
        v = self._sv_conf.get()
        self._lbl_conf.config(text=f"{v:.0%}")
        self._model.conf = v

    # ── Cameras ───────────────────────────────────────────────────────────────

    def _set_camera_controls(self):
        # Locked while scanning or while a feed is starting up; otherwise the
        # camera can be changed, including while the feed is live.
        busy = self._scanning or self._starting
        self._btn_rescan.config(state=tk.DISABLED if busy else tk.NORMAL)
        self._cmb_camera.config(
            state=tk.DISABLED if busy or not self._cameras else "readonly")

    def _scan_cameras(self):
        if self._scanning or self._starting:
            return
        self._scanning = True
        self._set_camera_controls()
        self._sv_camera.set("Scanning for cameras…")
        # The live camera may refuse a second open, so don't probe it.
        live = (self._controller.source,) if self._controller.is_running else ()
        self._in_background(lambda: list_cameras(assume_present=live),
                            self._scan_done)

    def _scan_done(self, cameras):
        if isinstance(cameras, Exception):   # a failed scan found nothing
            cameras = []
        self._scanning = False
        self._none_found = not cameras
        if cameras:
            self._log_write(f"◆ {plural(len(cameras), 'camera')} found", "div")
        else:
            # The scan can miss a camera that will still open (busy, or only
            # reachable through Media Foundation), so offer the laptop camera.
            cameras = [LAPTOP_CAMERA]
            self._log_write("◆ No other camera found, using the laptop camera.",
                            "div")
        self._cameras = cameras
        self._cmb_camera.config(values=[camera_label(i) for i in cameras])
        if self._camera not in cameras:
            self._camera = cameras[0]
        self._sv_camera.set(camera_label(self._camera))
        self._set_camera_controls()

    def _on_camera_selected(self, _=None):
        self._cmb_camera.selection_clear()
        label = self._sv_camera.get()
        index = next((i for i in self._cameras if camera_label(i) == label), None)
        if index is None or index == self._camera:
            self._sv_camera.set(camera_label(self._camera))
            return
        self._camera = index
        self._log_write(f"◆ camera switched → {camera_label(index)}", "div")
        if self._controller.is_running:
            # Release the old camera completely before opening the new one.
            self._on_stop()
            self._on_start()

    # ── Video area when idle ──────────────────────────────────────────────────

    def _on_canvas_resize(self, event=None):
        if self._controller.is_running or self.replaying:
            return
        if self._idle_msg is None:
            self._display.draw_placeholder()
        else:
            self._display.show_message(*self._idle_msg)

    def _show_idle(self, title: str, hint: str = "",
                   color: str = Palette.FG_SOFT):
        self._idle_msg = (title, hint, color)
        if not self.replaying:   # a replay keeps the screen until "Continue"
            self._display.show_message(*self._idle_msg)

    # ── Frame polling ─────────────────────────────────────────────────────────

    def _poll_frames(self):
        data = self._controller.poll_frame()
        if data is not None:
            frame, result = data
            self._last_frame = frame
            self._replay.add(frame)
            if not self._btn_replay.enabled:
                self._btn_replay.set_enabled(True)
            if not self.replaying:
                self._display.render(frame)
            self._update_stats(result)
        if self._controller.is_running:
            self._poll_id = self.after(30, self._poll_frames)

    def _update_stats(self, result: DetectionResult):
        n    = result.count
        conf = result.best_confidence
        self._sv_best.set(f"{conf:.0%}" if conf > 0 else "—")
        fps = self._controller.fps
        self._sv_fps.set(f"{fps:.1f}" if fps > 0 else "—")

        # Feed Sanad with the latest detection data
        self._sanad.feed_detection(n, conf)

        if n > 0:
            self.title(f"HawkSight  —  {plural(n, 'gas cylinder')} spotted!")
            self._alert_blink.start()
        else:
            self.title(APP_TITLE)
            if self._alert_blink.running:
                self._reset_alert()

        # Detection log — debounced (log on count change or every 2 s)
        now = time.monotonic()
        count_changed = n != self._last_log_count
        time_elapsed  = now - self._last_log_time >= 2.0
        if count_changed or (n > 0 and time_elapsed):
            ts = datetime.now().strftime("%H:%M:%S")
            if n > 0:
                self._log_write(f"[{ts}]  {plural(n, 'cylinder')}  ({conf:.0%})",
                                "detect")
            elif self._last_log_count > 0:
                self._log_write(f"[{ts}]  — cleared", "clear")
            self._last_log_count = n
            self._last_log_time  = now

    # ── Alert animation ───────────────────────────────────────────────────────

    def _paint_alert(self, on: bool):
        P = Palette
        self._light.itemconfig(self._light_dot,
                               fill=P.LIGHT_ON if on else P.LIGHT_DIM)
        self._border.config(bg=P.ACCENT_LT if on else P.ACCENT_DK)

    def _reset_alert(self):
        self._alert_blink.stop()
        self._light.itemconfig(self._light_dot, fill=Palette.LIGHT_OFF)
        self._border.config(bg=Palette.ACCENT)

    # ── Log helpers ───────────────────────────────────────────────────────────

    def _log_write(self, text: str, tag: str = ""):
        self._log.config(state=tk.NORMAL)
        self._log.insert(tk.END, text + "\n", tag or ())
        self._log.see(tk.END)
        self._log.config(state=tk.DISABLED)

    def _clear_log(self):
        self._log.config(state=tk.NORMAL)
        self._log.delete("1.0", tk.END)
        self._log.config(state=tk.DISABLED)

    # ── Lifecycle ─────────────────────────────────────────────────────────────

    def on_close(self):
        # Cancel every scheduled callback (frame polling, scan wait, replay,
        # status restore, …) so none fires after the window is gone.
        for after_id in self.tk.splitlist(self.tk.call("after", "info")):
            self.after_cancel(after_id)
        self._ears.finish()
        self._mouth.stop()
        self._controller.stop()
        self.destroy()


# ─── Entry point ─────────────────────────────────────────────────────────────

if __name__ == "__main__":
    app = HawkSightApp()
    app.protocol("WM_DELETE_WINDOW", app.on_close)
    app.mainloop()
