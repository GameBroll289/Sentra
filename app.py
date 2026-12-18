"""
app.py — Thread-safe Tkinter GUI for Sentra.

"Sentra — Identity-Aware Surveillance & Intruder Tracking System"
Coordinates dedicated background threads for webcam capture, two-stage AI inference,
2-second known_faces/ folder sync, FFmpeg H.264 MP4 encoding, and Meta WhatsApp
Cloud API v25.0 dispatch. All Tkinter widget updates go through root.after(0, ...).
"""

from __future__ import annotations

import os
import re
import sys
import threading
import time
import tkinter as tk
from collections import deque
from datetime import datetime
from pathlib import Path
from tkinter import filedialog, messagebox, ttk
from typing import Any, Callable, Optional

import cv2
import numpy as np
from PIL import Image, ImageTk

from config import (
    APP_TITLE,
    CAMERA_INDEX,
    ENROLL_MIN_SHARPNESS,
    KNOWN_FACES_DIR,
    MIN_PERSON_BOX_AREA_RATIO,
    MIN_PERSON_TRACK_FRAMES,
    SENTRY_PERSON_CONF,
    WATCHLIST_PERSON_CONF,
    YOLO_IMGSZ,
    YOLO_IMGSZ_OPTIONS,
    ConfigManager,
    ensure_directories,
    resolve_ffmpeg_exe,
    sanitize_person_name,
    sanitize_phone_display,
)
from database import FaceDatabase
from notifier import WhatsAppNotifier
from recorder import ClipRecorder
from tracker import ANGLE_SPECS, CapturedAngle, TwoStageTracker

# Dark modern palette
BG_ROOT = "#0f141c"
BG_PANEL = "#171f2b"
BG_CARD = "#1e2838"
BG_INPUT = "#111822"
BORDER_COLOR = "#2c394e"
FG_TEXT = "#edf2f7"
FG_MUTED = "#94a3b8"
ACCENT_BLUE = "#3b82f6"
ACCENT_BLUE_HOVER = "#2563eb"
COLOR_GREEN = "#22c55e"
COLOR_YELLOW = "#eab308"
COLOR_RED = "#ef4444"
COLOR_ORANGE = "#f97316"

PHONE_VALIDATE_RE = re.compile(r"^\+\d{7,15}$")


class EnrollPersonDialog(tk.Toplevel):
    """Modal dark-themed dialog to select an existing person or enter a new name + custom message."""

    def __init__(
        self,
        parent: tk.Tk,
        title: str,
        default_msg_hint: str,
        existing_names: Optional[list[str]] = None,
        existing_custom_messages: Optional[dict[str, str]] = None,
    ) -> None:
        super().__init__(parent)
        self.title(title)
        self.configure(bg=BG_PANEL)
        self.resizable(False, False)
        self.transient(parent)
        self.grab_set()

        self.result: Optional[tuple[str, Optional[str]]] = None
        self._existing_names = sorted(existing_names or [])
        self._existing_set = set(self._existing_names)
        self._existing_msgs = dict(existing_custom_messages or {})
        self._initial_custom_msg: str = ""

        container = tk.Frame(self, bg=BG_PANEL, padx=18, pady=16)
        container.pack(fill="both", expand=True)

        tk.Label(
            container,
            text="Person Name (select existing to append, or type a new name):",
            bg=BG_PANEL,
            fg=FG_TEXT,
            font=("Segoe UI", 10, "bold"),
        ).pack(anchor="w")

        self.name_var = tk.StringVar()
        self.name_combo = ttk.Combobox(
            container,
            textvariable=self.name_var,
            values=self._existing_names,
            width=42,
            font=("Segoe UI", 10),
        )
        self.name_combo.pack(fill="x", pady=(6, 4), ipady=3)
        self.name_combo.bind("<<ComboboxSelected>>", lambda _e: self._on_name_changed())
        self.name_combo.bind("<KeyRelease>", lambda _e: self._on_name_changed())

        self.append_hint_var = tk.StringVar(
            value="Type a new name or pick an existing profile to append additional photos."
        )
        tk.Label(
            container,
            textvariable=self.append_hint_var,
            bg=BG_PANEL,
            fg=ACCENT_BLUE,
            font=("Segoe UI", 8),
        ).pack(anchor="w", pady=(0, 10))

        tk.Label(
            container,
            text="Optional Custom Alert Message (leave blank to preserve/use default):",
            bg=BG_PANEL,
            fg=FG_TEXT,
            font=("Segoe UI", 10, "bold"),
        ).pack(anchor="w")

        tk.Label(
            container,
            text="Placeholders: {name}, {time}, {confidence}, {mode}, {duration}",
            bg=BG_PANEL,
            fg=FG_MUTED,
            font=("Segoe UI", 8),
        ).pack(anchor="w", pady=(2, 4))

        self.msg_var = tk.StringVar()
        self.msg_entry = tk.Entry(
            container,
            textvariable=self.msg_var,
            width=44,
            bg=BG_INPUT,
            fg=FG_TEXT,
            insertbackground=FG_TEXT,
            relief="flat",
            highlightthickness=1,
            highlightbackground=BORDER_COLOR,
            highlightcolor=ACCENT_BLUE,
            font=("Segoe UI", 10),
        )
        self.msg_entry.pack(fill="x", pady=(0, 6), ipady=5)

        tk.Label(
            container,
            text=f"Global default: {default_msg_hint[:72]}...",
            bg=BG_PANEL,
            fg=FG_MUTED,
            font=("Segoe UI", 8),
        ).pack(anchor="w", pady=(0, 14))

        btn_row = tk.Frame(container, bg=BG_PANEL)
        btn_row.pack(fill="x")

        tk.Button(
            btn_row,
            text="Cancel",
            command=self._on_cancel,
            bg=BG_CARD,
            fg=FG_TEXT,
            activebackground=BORDER_COLOR,
            activeforeground=FG_TEXT,
            relief="flat",
            padx=14,
            pady=6,
            cursor="hand2",
        ).pack(side="right", padx=(8, 0))

        tk.Button(
            btn_row,
            text="Continue",
            command=self._on_confirm,
            bg=ACCENT_BLUE,
            fg="#ffffff",
            activebackground=ACCENT_BLUE_HOVER,
            activeforeground="#ffffff",
            relief="flat",
            padx=16,
            pady=6,
            font=("Segoe UI", 9, "bold"),
            cursor="hand2",
        ).pack(side="right")

        self.bind("<Return>", lambda _e: self._on_confirm())
        self.bind("<Escape>", lambda _e: self._on_cancel())

        self.update_idletasks()
        px = parent.winfo_rootx() + (parent.winfo_width() - self.winfo_width()) // 2
        py = parent.winfo_rooty() + (parent.winfo_height() - self.winfo_height()) // 2
        self.geometry(f"+{max(0, px)}+{max(0, py)}")
        self.name_combo.focus_set()

    def _on_name_changed(self) -> None:
        sanitized = sanitize_person_name(self.name_var.get())
        if sanitized in self._existing_set:
            existing_msg = self._existing_msgs.get(sanitized, "")
            self._initial_custom_msg = existing_msg
            if existing_msg and not self.msg_var.get().strip():
                self.msg_var.set(existing_msg)
            self.append_hint_var.set(
                f"Existing profile '{sanitized}' selected — new shots will be appended without overwriting."
            )
        else:
            self._initial_custom_msg = ""
            self.append_hint_var.set(
                "New profile — will create known_faces/<Name>/."
                if sanitized
                else "Type a new name or pick an existing profile to append additional photos."
            )

    def _on_confirm(self) -> None:
        sanitized = sanitize_person_name(self.name_var.get())
        if not sanitized:
            messagebox.showwarning(
                "Invalid Name",
                "Please enter a valid person name (letters, numbers, or spaces).",
                parent=self,
            )
            return
        typed_msg = self.msg_var.get().strip()
        if sanitized in self._existing_set and typed_msg == self._initial_custom_msg:
            # Preserve existing custom message untouched when appending
            custom_out: Optional[str] = None
        else:
            custom_out = typed_msg if typed_msg else None
        self.result = (sanitized, custom_out)
        self.destroy()

    def _on_cancel(self) -> None:
        self.result = None
        self.destroy()


class FaceReviewDialog(tk.Toplevel):
    """Scrollable multi-shot pre-save review dialog with Extend 180°, Add Pass, Retake, and Delete."""

    def __init__(
        self,
        parent: tk.Tk,
        person_name: str,
        shots: list[CapturedAngle],
        min_sharpness: float,
        on_delete_shot: Optional[Callable[[int], None]] = None,
    ) -> None:
        super().__init__(parent)
        self.title(f"Review FaceID Captures — {person_name}")
        self.configure(bg=BG_PANEL)
        self.resizable(True, True)
        self.transient(parent)
        self.grab_set()

        self.action: tuple[str, Optional[int]] = ("cancel", None)
        self._shots: list[CapturedAngle] = list(shots)
        self._min_sharpness = min_sharpness
        self._on_delete_shot = on_delete_shot
        self._thumb_refs: list[ImageTk.PhotoImage] = []

        root_box = tk.Frame(self, bg=BG_PANEL, padx=18, pady=16)
        root_box.pack(fill="both", expand=True)

        self.header_var = tk.StringVar()
        tk.Label(
            root_box,
            textvariable=self.header_var,
            bg=BG_PANEL,
            fg=FG_TEXT,
            font=("Segoe UI", 13, "bold"),
        ).pack(anchor="w")
        tk.Label(
            root_box,
            text=(
                f"Inspect sharpness (min: {min_sharpness:.0f}). "
                f"Shots append safely to known_faces/{person_name}/ without overwriting."
            ),
            bg=BG_PANEL,
            fg=FG_MUTED,
            font=("Segoe UI", 9),
        ).pack(anchor="w", pady=(2, 12))

        # Scrollable grid container for arbitrary number of shots
        grid_wrap = tk.Frame(root_box, bg=BG_INPUT, highlightthickness=1, highlightbackground=BORDER_COLOR)
        grid_wrap.pack(fill="both", expand=True)

        self._canvas = tk.Canvas(
            grid_wrap,
            bg=BG_PANEL,
            highlightthickness=0,
            borderwidth=0,
            width=790,
            height=380,
        )
        v_scroll = ttk.Scrollbar(grid_wrap, orient="vertical", command=self._canvas.yview)
        self._canvas.configure(yscrollcommand=v_scroll.set)
        self._canvas.pack(side="left", fill="both", expand=True)
        v_scroll.pack(side="right", fill="y")

        self._cards_frame = tk.Frame(self._canvas, bg=BG_PANEL, padx=8, pady=8)
        self._canvas.create_window((0, 0), window=self._cards_frame, anchor="nw")
        self._cards_frame.bind(
            "<Configure>",
            lambda _e: self._canvas.configure(scrollregion=self._canvas.bbox("all")),
        )

        # Action bar
        btn_row = tk.Frame(root_box, bg=BG_PANEL)
        btn_row.pack(fill="x", pady=(14, 0))

        tk.Button(
            btn_row,
            text="Cancel",
            command=lambda: self._finish("cancel", None),
            bg=BG_CARD,
            fg=COLOR_RED,
            activebackground=BORDER_COLOR,
            activeforeground=COLOR_RED,
            relief="flat",
            padx=12,
            pady=7,
            font=("Segoe UI", 9, "bold"),
            cursor="hand2",
        ).pack(side="left")

        tk.Button(
            btn_row,
            text="Retake All",
            command=lambda: self._finish("retake_all", None),
            bg=BG_CARD,
            fg=FG_TEXT,
            activebackground=BORDER_COLOR,
            activeforeground=FG_TEXT,
            relief="flat",
            padx=12,
            pady=7,
            font=("Segoe UI", 9),
            cursor="hand2",
        ).pack(side="left", padx=(8, 0))

        tk.Button(
            btn_row,
            text="Add Another Pass (Glasses / Lighting)",
            command=lambda: self._finish("add_pass", None),
            bg=BG_CARD,
            fg="#93c5fd",
            activebackground=BORDER_COLOR,
            activeforeground="#ffffff",
            relief="flat",
            padx=12,
            pady=7,
            font=("Segoe UI", 9, "bold"),
            cursor="hand2",
        ).pack(side="left", padx=(8, 0))

        tk.Button(
            btn_row,
            text="Continue Extended 180° Scan",
            command=lambda: self._finish("extended", None),
            bg=ACCENT_BLUE,
            fg="#ffffff",
            activebackground=ACCENT_BLUE_HOVER,
            activeforeground="#ffffff",
            relief="flat",
            padx=12,
            pady=7,
            font=("Segoe UI", 9, "bold"),
            cursor="hand2",
        ).pack(side="left", padx=(8, 0))

        self.save_btn = tk.Button(
            btn_row,
            text="Save Profile",
            command=lambda: self._finish("save", None),
            bg=COLOR_GREEN,
            fg="#09150d",
            activebackground="#16a34a",
            activeforeground="#ffffff",
            relief="flat",
            padx=16,
            pady=7,
            font=("Segoe UI", 10, "bold"),
            cursor="hand2",
        )
        self.save_btn.pack(side="right")

        self._person_name = person_name
        self._render_cards()

        self.protocol("WM_DELETE_WINDOW", lambda: self._finish("cancel", None))
        self.bind("<Escape>", lambda _e: self._finish("cancel", None))

        self.update_idletasks()
        px = parent.winfo_rootx() + (parent.winfo_width() - self.winfo_width()) // 2
        py = parent.winfo_rooty() + (parent.winfo_height() - self.winfo_height()) // 2
        self.geometry(f"+{max(0, px)}+{max(0, py)}")

    def _render_cards(self) -> None:
        for child in self._cards_frame.winfo_children():
            child.destroy()
        self._thumb_refs.clear()

        count = len(self._shots)
        self.header_var.set(f"Review Captured Shots for '{self._person_name}' ({count} shot{'s' if count != 1 else ''})")
        self.save_btn.configure(
            text=f"Save Profile ({count})",
            state="normal" if count > 0 else "disabled",
        )

        cols = 3
        for idx, cap in enumerate(self._shots):
            row_i = idx // cols
            col_i = idx % cols
            angle_title = ANGLE_SPECS.get(cap.angle, (cap.angle.title(), ""))[0]

            card = tk.Frame(
                self._cards_frame,
                bg=BG_CARD,
                padx=10,
                pady=10,
                highlightthickness=1,
                highlightbackground=BORDER_COLOR,
            )
            card.grid(row=row_i, column=col_i, padx=6, pady=6, sticky="n")

            tk.Label(
                card,
                text=f"#{idx + 1} {angle_title}",
                bg=BG_CARD,
                fg=FG_TEXT,
                font=("Segoe UI", 10, "bold"),
            ).pack(pady=(0, 6))

            thumb = self._make_thumbnail(cap.frame_bgr, 220, 160)
            self._thumb_refs.append(thumb)
            tk.Label(card, image=thumb, bg="#070a0f").pack()

            tk.Label(
                card,
                text=f"Sharpness: {cap.sharpness:.1f} / {self._min_sharpness:.0f}",
                bg=BG_CARD,
                fg=COLOR_GREEN,
                font=("Consolas", 9, "bold"),
            ).pack(pady=(8, 2))

            tk.Label(
                card,
                text=f"Yaw: {cap.yaw:+.1f}d  Pitch: {cap.pitch:+.1f}d",
                bg=BG_CARD,
                fg=FG_MUTED,
                font=("Consolas", 8),
            ).pack(pady=(0, 8))

            card_btns = tk.Frame(card, bg=BG_CARD)
            card_btns.pack(fill="x")

            tk.Button(
                card_btns,
                text="Retake",
                command=lambda sid=cap.shot_id: self._finish("retake_shot", sid),
                bg=BG_PANEL,
                fg=FG_TEXT,
                activebackground=BORDER_COLOR,
                activeforeground=FG_TEXT,
                relief="flat",
                padx=10,
                pady=4,
                font=("Segoe UI", 8, "bold"),
                cursor="hand2",
            ).pack(side="left", fill="x", expand=True, padx=(0, 4))

            tk.Button(
                card_btns,
                text="Delete",
                command=lambda sid=cap.shot_id: self._delete_one(sid),
                bg=BG_PANEL,
                fg=COLOR_RED,
                activebackground=BORDER_COLOR,
                activeforeground=COLOR_RED,
                relief="flat",
                padx=10,
                pady=4,
                font=("Segoe UI", 8),
                cursor="hand2",
            ).pack(side="right", fill="x", expand=True, padx=(4, 0))

    def _delete_one(self, shot_id: int) -> None:
        self._shots = [s for s in self._shots if s.shot_id != shot_id]
        if self._on_delete_shot:
            self._on_delete_shot(shot_id)
        self._render_cards()

    def _make_thumbnail(self, frame_bgr: np.ndarray, max_w: int, max_h: int) -> ImageTk.PhotoImage:
        fh, fw = frame_bgr.shape[:2]
        scale = min(max_w / float(fw), max_h / float(fh))
        nw = max(1, int(fw * scale))
        nh = max(1, int(fh * scale))
        resized = cv2.resize(frame_bgr, (nw, nh), interpolation=cv2.INTER_AREA)
        rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)
        return ImageTk.PhotoImage(image=Image.fromarray(rgb))

    def _finish(self, action: str, shot_id: Optional[int]) -> None:
        self.action = (action, shot_id)
        self.destroy()


class SentraApp:
    """Main Tkinter desktop application for Sentra."""

    def __init__(self, root: tk.Tk) -> None:
        self.root = root
        self.root.title(APP_TITLE)
        self.root.geometry("1220x820")
        self.root.minsize(1020, 700)
        self.root.configure(bg=BG_ROOT)

        ensure_directories()
        self.config = ConfigManager()

        # Thread synchronization primitives
        self._stop_event = threading.Event()
        self._monitoring_event = threading.Event()
        self._monitoring_event.set()
        self._frame_lock = threading.Lock()
        self._display_lock = threading.Lock()
        self._fps_lock = threading.Lock()
        self._cam_fps: float = 0.0
        self._inf_fps: float = 0.0
        self._latest_raw_frame: Optional[np.ndarray] = None
        self._latest_display_frame: Optional[np.ndarray] = None
        self._cap: Optional[cv2.VideoCapture] = None
        self._camera_ready: bool = False
        self._photo_image: Optional[ImageTk.PhotoImage] = None
        self._active_review_dialog: Optional[FaceReviewDialog] = None
        self._console_visible: bool = bool(self.config.get("show_console", False))
        self._log_buffer: deque[str] = deque(maxlen=300)
        self._latest_log_line: str = "Ready."

        # Core backend services
        self.database = FaceDatabase(
            config=self.config,
            log_callback=self.log_async,
            sync_callback=self._on_database_synced,
        )
        self.notifier = WhatsAppNotifier(
            config=self.config,
            log_callback=self.log_async,
        )
        self.recorder = ClipRecorder(
            config=self.config,
            notifier=self.notifier,
            log_callback=self.log_async,
        )
        self.tracker = TwoStageTracker(
            config=self.config,
            database=self.database,
            log_callback=self.log_async,
        )

        self._configure_styles()
        self._build_ui()
        self._load_settings_into_ui()
        self._refresh_recipients_tree()

        # Startup environment diagnostics (FFmpeg & webcam index 0)
        self._run_startup_check()

        # Start background subsystems
        self.notifier.start()
        self.recorder.start()
        self.database.start_auto_sync()

        self._capture_thread = threading.Thread(
            target=self._camera_capture_loop,
            name="Sentra-CameraCapture",
            daemon=True,
        )
        self._inference_thread = threading.Thread(
            target=self._inference_loop,
            name="Sentra-InferenceTracker",
            daemon=True,
        )
        self._capture_thread.start()
        self._inference_thread.start()

        self.root.protocol("WM_DELETE_WINDOW", self.on_close)
        self.root.after(33, self._ui_refresh_tick)

    # ------------------------------------------------------------------
    # Theme & UI Construction
    # ------------------------------------------------------------------
    def _configure_styles(self) -> None:
        style = ttk.Style(self.root)
        style.theme_use("clam")

        style.configure(".", background=BG_ROOT, foreground=FG_TEXT, font=("Segoe UI", 10))
        style.configure("TFrame", background=BG_ROOT)
        style.configure("Panel.TFrame", background=BG_PANEL)
        style.configure("Card.TFrame", background=BG_CARD)

        style.configure("TNotebook", background=BG_ROOT, borderwidth=0)
        style.configure(
            "TNotebook.Tab",
            background=BG_PANEL,
            foreground=FG_MUTED,
            padding=(18, 9),
            font=("Segoe UI", 10, "bold"),
            borderwidth=0,
        )
        style.map(
            "TNotebook.Tab",
            background=[("selected", BG_CARD), ("active", BG_CARD)],
            foreground=[("selected", FG_TEXT), ("active", FG_TEXT)],
        )

        style.configure(
            "TRadiobutton",
            background=BG_CARD,
            foreground=FG_TEXT,
            font=("Segoe UI", 10, "bold"),
            indicatorcolor=BG_INPUT,
        )
        style.map(
            "TRadiobutton",
            background=[("active", BG_CARD)],
            indicatorcolor=[("selected", ACCENT_BLUE)],
        )

        style.configure(
            "Treeview",
            background=BG_INPUT,
            fieldbackground=BG_INPUT,
            foreground=FG_TEXT,
            rowheight=28,
            borderwidth=0,
            font=("Segoe UI", 10),
        )
        style.configure(
            "Treeview.Heading",
            background=BG_CARD,
            foreground=FG_TEXT,
            font=("Segoe UI", 10, "bold"),
            relief="flat",
        )
        style.map("Treeview", background=[("selected", ACCENT_BLUE)])

        style.configure(
            "Horizontal.TScale",
            background=BG_PANEL,
            troughcolor=BG_INPUT,
        )
        style.configure(
            "TCombobox",
            fieldbackground=BG_INPUT,
            background=BG_CARD,
            foreground=FG_TEXT,
            arrowcolor=FG_TEXT,
        )
        style.map(
            "TCombobox",
            fieldbackground=[("readonly", BG_INPUT)],
            foreground=[("readonly", FG_TEXT)],
        )

    def _build_ui(self) -> None:
        # --- Top Header Bar ---
        header = tk.Frame(self.root, bg=BG_PANEL, height=58, padx=16, pady=10)
        header.pack(fill="x", side="top")
        header.pack_propagate(False)

        title_wrap = tk.Frame(header, bg=BG_PANEL)
        title_wrap.pack(side="left", fill="y")

        tk.Label(
            title_wrap,
            text="SENTRA",
            bg=BG_PANEL,
            fg=FG_TEXT,
            font=("Segoe UI", 16, "bold"),
        ).pack(side="left")

        tk.Label(
            title_wrap,
            text="  |  Identity-Aware Surveillance",
            bg=BG_PANEL,
            fg=FG_MUTED,
            font=("Segoe UI", 10),
        ).pack(side="left", pady=(3, 0))

        badges_wrap = tk.Frame(header, bg=BG_PANEL)
        badges_wrap.pack(side="right", fill="y")

        self.rec_badge_var = tk.StringVar(value="IDLE")
        self.rec_badge_lbl = tk.Label(
            badges_wrap,
            textvariable=self.rec_badge_var,
            bg=BG_CARD,
            fg=FG_MUTED,
            font=("Consolas", 10, "bold"),
            padx=12,
            pady=4,
        )
        self.rec_badge_lbl.pack(side="right", padx=(8, 0))

        self.identity_badge_var = tk.StringVar(value="Identities: 0 (0 embeddings)")
        self.identity_badge_lbl = tk.Label(
            badges_wrap,
            textvariable=self.identity_badge_var,
            bg=BG_CARD,
            fg=FG_TEXT,
            font=("Segoe UI", 9, "bold"),
            padx=12,
            pady=4,
        )
        self.identity_badge_lbl.pack(side="right", padx=(8, 0))

        self.mode_badge_var = tk.StringVar(value="MODE: WATCHLIST")
        self.mode_badge_lbl = tk.Label(
            badges_wrap,
            textvariable=self.mode_badge_var,
            bg=ACCENT_BLUE,
            fg="#ffffff",
            font=("Segoe UI", 9, "bold"),
            padx=12,
            pady=4,
        )
        self.mode_badge_lbl.pack(side="right")

        self.console_toggle_btn = tk.Button(
            badges_wrap,
            text="Hide Console" if self._console_visible else "Show Console",
            command=self._on_toggle_console,
            bg=BG_CARD,
            fg=FG_TEXT,
            activebackground=BORDER_COLOR,
            activeforeground=FG_TEXT,
            relief="flat",
            padx=10,
            pady=3,
            font=("Segoe UI", 9, "bold"),
            cursor="hand2",
        )
        self.console_toggle_btn.pack(side="right", padx=(0, 8))

        # --- Main Notebook Tabs ---
        self.notebook = ttk.Notebook(self.root)
        self.notebook.pack(fill="both", expand=True, padx=12, pady=(8, 12))

        self.tab_monitor = ttk.Frame(self.notebook, style="TFrame")
        self.tab_recipients = ttk.Frame(self.notebook, style="TFrame")
        self.tab_settings = ttk.Frame(self.notebook, style="TFrame")

        self.notebook.add(self.tab_monitor, text="  Live Monitor  ")
        self.notebook.add(self.tab_recipients, text="  Alert Recipients  ")
        self.notebook.add(self.tab_settings, text="  Settings  ")

        self._build_monitor_tab()
        self._build_recipients_tab()
        self._build_settings_tab()

    def _build_monitor_tab(self) -> None:
        # Top control bar (mode switcher + face enrollment buttons)
        ctrl_bar = tk.Frame(self.tab_monitor, bg=BG_CARD, padx=12, pady=10)
        ctrl_bar.pack(fill="x", pady=(8, 8))

        mode_frame = tk.Frame(ctrl_bar, bg=BG_CARD)
        mode_frame.pack(side="left")

        tk.Label(
            mode_frame,
            text="Operating Mode:",
            bg=BG_CARD,
            fg=FG_MUTED,
            font=("Segoe UI", 9, "bold"),
        ).pack(side="left", padx=(0, 8))

        self.mode_var = tk.StringVar(value=str(self.config.get("mode", "watchlist")))
        ttk.Radiobutton(
            mode_frame,
            text="Watchlist (Record Targets)",
            variable=self.mode_var,
            value="watchlist",
            command=self._on_mode_changed,
        ).pack(side="left", padx=(0, 12))

        ttk.Radiobutton(
            mode_frame,
            text="Sentry (Record Everyone Else)",
            variable=self.mode_var,
            value="sentry",
            command=self._on_mode_changed,
        ).pack(side="left")

        btn_frame = tk.Frame(ctrl_bar, bg=BG_CARD)
        btn_frame.pack(side="right")

        self.toggle_monitor_btn = tk.Button(
            btn_frame,
            text="Stop Monitoring",
            command=self._on_toggle_monitoring,
            bg=COLOR_RED,
            fg="#ffffff",
            activebackground="#dc2626",
            activeforeground="#ffffff",
            relief="flat",
            padx=12,
            pady=6,
            font=("Segoe UI", 9, "bold"),
            cursor="hand2",
        )
        self.toggle_monitor_btn.pack(side="left", padx=(0, 8))

        self.enroll_btn = tk.Button(
            btn_frame,
            text="Enroll Face (1-Go FaceID Scan)",
            command=self._on_start_faceid_enroll,
            bg=ACCENT_BLUE,
            fg="#ffffff",
            activebackground=ACCENT_BLUE_HOVER,
            activeforeground="#ffffff",
            relief="flat",
            padx=12,
            pady=6,
            font=("Segoe UI", 9, "bold"),
            cursor="hand2",
        )
        self.enroll_btn.pack(side="left", padx=(0, 8))

        self.snap_angle_btn = tk.Button(
            btn_frame,
            text="Snap Current Angle",
            command=self._on_snap_current_angle,
            bg=COLOR_GREEN,
            fg="#09150d",
            activebackground="#16a34a",
            activeforeground="#ffffff",
            relief="flat",
            padx=12,
            pady=6,
            font=("Segoe UI", 9, "bold"),
            cursor="hand2",
        )
        # Hidden until a 1-Go FaceID scan is active

        self.cancel_scan_btn = tk.Button(
            btn_frame,
            text="Cancel Scan",
            command=self._on_cancel_faceid_enroll,
            bg=COLOR_RED,
            fg="#ffffff",
            activebackground="#dc2626",
            activeforeground="#ffffff",
            relief="flat",
            padx=12,
            pady=6,
            font=("Segoe UI", 9, "bold"),
            cursor="hand2",
        )
        # Hidden until a 1-Go FaceID scan is active

        self.enroll_file_btn = tk.Button(
            btn_frame,
            text="+ Enroll from Image File",
            command=self._on_enroll_from_file,
            bg=BG_PANEL,
            fg=FG_TEXT,
            activebackground=BORDER_COLOR,
            activeforeground=FG_TEXT,
            relief="flat",
            padx=12,
            pady=6,
            font=("Segoe UI", 9),
            cursor="hand2",
        )
        self.enroll_file_btn.pack(side="left", padx=(0, 8))

        self.open_faces_btn = tk.Button(
            btn_frame,
            text="Open Faces Folder",
            command=self._on_open_faces_folder,
            bg=BG_PANEL,
            fg=FG_TEXT,
            activebackground=BORDER_COLOR,
            activeforeground=FG_TEXT,
            relief="flat",
            padx=12,
            pady=6,
            font=("Segoe UI", 9),
            cursor="hand2",
        )
        self.open_faces_btn.pack(side="left")

        # Main monitor container (video expands cleanly when console is collapsed)
        self.monitor_body = tk.Frame(self.tab_monitor, bg=BG_ROOT)
        self.monitor_body.pack(fill="both", expand=True)

        self.video_card = tk.Frame(
            self.monitor_body,
            bg="#070a0f",
            highlightthickness=1,
            highlightbackground=BORDER_COLOR,
        )
        self.video_label = tk.Label(
            self.video_card,
            text="Initializing Webcam (index 0) & CPU AI Models (YOLO11n + InsightFace buffalo_l)...",
            bg="#070a0f",
            fg=FG_MUTED,
            font=("Segoe UI", 11),
        )
        self.video_label.pack(fill="both", expand=True)
        self.video_card.pack(fill="both", expand=True)

        # Slim 1-line status bar shown when console is collapsed
        self.status_bar_frame = tk.Frame(
            self.monitor_body,
            bg=BG_PANEL,
            height=28,
            padx=10,
            pady=4,
            highlightthickness=1,
            highlightbackground=BORDER_COLOR,
        )
        self.status_bar_frame.pack_propagate(False)

        self.status_bar_state_var = tk.StringVar(value="WATCHLIST | IDLE")
        tk.Label(
            self.status_bar_frame,
            textvariable=self.status_bar_state_var,
            bg=BG_CARD,
            fg=FG_TEXT,
            font=("Consolas", 9, "bold"),
            padx=8,
            pady=1,
        ).pack(side="left", padx=(0, 10))

        self.status_bar_log_var = tk.StringVar(value="Ready.")
        tk.Label(
            self.status_bar_frame,
            textvariable=self.status_bar_log_var,
            bg=BG_PANEL,
            fg="#cbd5e1",
            font=("Consolas", 9),
            anchor="w",
        ).pack(side="left", fill="x", expand=True)

        # Collapsible Event Log panel
        self.log_card = tk.Frame(self.monitor_body, bg=BG_PANEL, padx=10, pady=8, height=185)
        self.log_card.pack_propagate(False)
        tk.Label(
            self.log_card,
            text="Live System & Surveillance Event Log",
            bg=BG_PANEL,
            fg=FG_MUTED,
            font=("Segoe UI", 9, "bold"),
        ).pack(anchor="w", pady=(0, 4))

        log_inner = tk.Frame(self.log_card, bg=BG_INPUT)
        log_inner.pack(fill="both", expand=True)

        self.log_text = tk.Text(
            log_inner,
            height=8,
            bg=BG_INPUT,
            fg="#cbd5e1",
            font=("Consolas", 9),
            relief="flat",
            state="disabled",
            wrap="word",
        )
        log_scroll = ttk.Scrollbar(log_inner, orient="vertical", command=self.log_text.yview)
        self.log_text.configure(yscrollcommand=log_scroll.set)
        self.log_text.pack(side="left", fill="both", expand=True, padx=6, pady=4)
        log_scroll.pack(side="right", fill="y")

        self._apply_console_visibility(persist=False)

    def _build_recipients_tab(self) -> None:
        wrapper = tk.Frame(self.tab_recipients, bg=BG_PANEL, padx=18, pady=16)
        wrapper.pack(fill="both", expand=True, pady=(8, 0))

        tk.Label(
            wrapper,
            text="WhatsApp Alert Recipients (Meta Cloud API v25.0)",
            bg=BG_PANEL,
            fg=FG_TEXT,
            font=("Segoe UI", 13, "bold"),
        ).pack(anchor="w")
        tk.Label(
            wrapper,
            text="Use international +CountryCode format (e.g. +923001234567). "
            "All enabled numbers receive finalized H.264 MP4 alerts.",
            bg=BG_PANEL,
            fg=FG_MUTED,
            font=("Segoe UI", 9),
        ).pack(anchor="w", pady=(2, 14))

        # Add recipient bar
        add_bar = tk.Frame(wrapper, bg=BG_CARD, padx=12, pady=10)
        add_bar.pack(fill="x", pady=(0, 12))

        tk.Label(add_bar, text="Phone (+CountryCode):", bg=BG_CARD, fg=FG_TEXT).pack(side="left")
        self.new_phone_var = tk.StringVar()
        tk.Entry(
            add_bar,
            textvariable=self.new_phone_var,
            width=22,
            bg=BG_INPUT,
            fg=FG_TEXT,
            insertbackground=FG_TEXT,
            relief="flat",
            highlightthickness=1,
            highlightbackground=BORDER_COLOR,
            font=("Segoe UI", 10),
        ).pack(side="left", padx=(8, 16), ipady=4)

        tk.Label(add_bar, text="Label (optional):", bg=BG_CARD, fg=FG_TEXT).pack(side="left")
        self.new_label_var = tk.StringVar()
        tk.Entry(
            add_bar,
            textvariable=self.new_label_var,
            width=22,
            bg=BG_INPUT,
            fg=FG_TEXT,
            insertbackground=FG_TEXT,
            relief="flat",
            highlightthickness=1,
            highlightbackground=BORDER_COLOR,
            font=("Segoe UI", 10),
        ).pack(side="left", padx=(8, 16), ipady=4)

        tk.Button(
            add_bar,
            text="+ Add Recipient",
            command=self._on_add_recipient,
            bg=ACCENT_BLUE,
            fg="#ffffff",
            activebackground=ACCENT_BLUE_HOVER,
            activeforeground="#ffffff",
            relief="flat",
            padx=14,
            pady=5,
            font=("Segoe UI", 9, "bold"),
            cursor="hand2",
        ).pack(side="left")

        # Recipients list
        tree_frame = tk.Frame(wrapper, bg=BG_INPUT)
        tree_frame.pack(fill="both", expand=True)

        cols = ("label", "phone", "status")
        self.recipients_tree = ttk.Treeview(
            tree_frame,
            columns=cols,
            show="headings",
            selectmode="browse",
        )
        self.recipients_tree.heading("label", text="Label")
        self.recipients_tree.heading("phone", text="WhatsApp Number")
        self.recipients_tree.heading("status", text="Status")
        self.recipients_tree.column("label", width=240)
        self.recipients_tree.column("phone", width=240)
        self.recipients_tree.column("status", width=140)

        rec_scroll = ttk.Scrollbar(tree_frame, orient="vertical", command=self.recipients_tree.yview)
        self.recipients_tree.configure(yscrollcommand=rec_scroll.set)
        self.recipients_tree.pack(side="left", fill="both", expand=True)
        rec_scroll.pack(side="right", fill="y")

        # Action bar
        actions = tk.Frame(wrapper, bg=BG_PANEL, pady=12)
        actions.pack(fill="x")

        tk.Button(
            actions,
            text="Enable / Disable Selected",
            command=self._on_toggle_recipient,
            bg=BG_CARD,
            fg=FG_TEXT,
            activebackground=BORDER_COLOR,
            activeforeground=FG_TEXT,
            relief="flat",
            padx=14,
            pady=7,
            cursor="hand2",
        ).pack(side="left", padx=(0, 8))

        tk.Button(
            actions,
            text="Remove Selected",
            command=self._on_remove_recipient,
            bg=BG_CARD,
            fg=COLOR_RED,
            activebackground=BORDER_COLOR,
            activeforeground=COLOR_RED,
            relief="flat",
            padx=14,
            pady=7,
            cursor="hand2",
        ).pack(side="left")

        tk.Button(
            actions,
            text="Send Test Video Alert (3s Webcam Clip)",
            command=self._on_send_test_alert,
            bg=COLOR_GREEN,
            fg="#09150d",
            activebackground="#16a34a",
            activeforeground="#ffffff",
            relief="flat",
            padx=16,
            pady=7,
            font=("Segoe UI", 9, "bold"),
            cursor="hand2",
        ).pack(side="right")

    def _build_settings_tab(self) -> None:
        outer = tk.Frame(self.tab_settings, bg=BG_PANEL)
        outer.pack(fill="both", expand=True, pady=(8, 0))

        canvas = tk.Canvas(outer, bg=BG_PANEL, highlightthickness=0, borderwidth=0)
        v_scroll = ttk.Scrollbar(outer, orient="vertical", command=canvas.yview)
        canvas.configure(yscrollcommand=v_scroll.set)
        canvas.pack(side="left", fill="both", expand=True)
        v_scroll.pack(side="right", fill="y")

        wrapper = tk.Frame(canvas, bg=BG_PANEL, padx=22, pady=16)
        win_id = canvas.create_window((0, 0), window=wrapper, anchor="nw")
        wrapper.bind(
            "<Configure>",
            lambda _e: canvas.configure(scrollregion=canvas.bbox("all")),
        )
        canvas.bind(
            "<Configure>",
            lambda e: canvas.itemconfigure(win_id, width=e.width),
        )

        tk.Label(
            wrapper,
            text="Surveillance & Meta Cloud API v25.0 Settings",
            bg=BG_PANEL,
            fg=FG_TEXT,
            font=("Segoe UI", 13, "bold"),
        ).grid(row=0, column=0, columnspan=3, sticky="w", pady=(0, 12))

        # Default Alert Message
        tk.Label(
            wrapper,
            text="Default Alert Message Template:",
            bg=BG_PANEL,
            fg=FG_TEXT,
            font=("Segoe UI", 10, "bold"),
        ).grid(row=1, column=0, sticky="w", pady=5)

        self.default_msg_var = tk.StringVar()
        tk.Entry(
            wrapper,
            textvariable=self.default_msg_var,
            width=72,
            bg=BG_INPUT,
            fg=FG_TEXT,
            insertbackground=FG_TEXT,
            relief="flat",
            highlightthickness=1,
            highlightbackground=BORDER_COLOR,
            font=("Segoe UI", 10),
        ).grid(row=1, column=1, columnspan=2, sticky="ew", padx=(14, 0), ipady=5)

        tk.Label(
            wrapper,
            text="Supports: {name}, {time}, {confidence}, {mode}, {duration}",
            bg=BG_PANEL,
            fg=FG_MUTED,
            font=("Segoe UI", 8),
        ).grid(row=2, column=1, columnspan=2, sticky="w", padx=(14, 0), pady=(0, 8))

        # Meta Permanent Access Token (masked)
        tk.Label(
            wrapper,
            text="Meta Permanent Access Token:",
            bg=BG_PANEL,
            fg=FG_TEXT,
            font=("Segoe UI", 10, "bold"),
        ).grid(row=3, column=0, sticky="w", pady=5)

        self.meta_token_var = tk.StringVar()
        self.meta_token_entry = tk.Entry(
            wrapper,
            textvariable=self.meta_token_var,
            show="*",
            width=58,
            bg=BG_INPUT,
            fg=FG_TEXT,
            insertbackground=FG_TEXT,
            relief="flat",
            highlightthickness=1,
            highlightbackground=BORDER_COLOR,
            font=("Segoe UI", 10),
        )
        self.meta_token_entry.grid(row=3, column=1, sticky="ew", padx=(14, 8), ipady=5)

        self.show_token_var = tk.BooleanVar(value=False)
        tk.Checkbutton(
            wrapper,
            text="Show",
            variable=self.show_token_var,
            command=self._toggle_token_visibility,
            bg=BG_PANEL,
            fg=FG_MUTED,
            selectcolor=BG_INPUT,
            activebackground=BG_PANEL,
            activeforeground=FG_TEXT,
        ).grid(row=3, column=2, sticky="w")

        # Meta Phone Number ID
        tk.Label(
            wrapper,
            text="Meta Phone Number ID (v25.0):",
            bg=BG_PANEL,
            fg=FG_TEXT,
            font=("Segoe UI", 10, "bold"),
        ).grid(row=4, column=0, sticky="w", pady=5)

        self.meta_phone_id_var = tk.StringVar()
        tk.Entry(
            wrapper,
            textvariable=self.meta_phone_id_var,
            width=40,
            bg=BG_INPUT,
            fg=FG_TEXT,
            insertbackground=FG_TEXT,
            relief="flat",
            highlightthickness=1,
            highlightbackground=BORDER_COLOR,
            font=("Segoe UI", 10),
        ).grid(row=4, column=1, sticky="w", padx=(14, 0), ipady=5)

        # Sliders: ArcFace Threshold + Watchlist Person Conf + Sentry Person Conf
        self.threshold_var = tk.DoubleVar(value=0.50)
        self.threshold_readout_var = tk.StringVar(value="0.50")
        self.watchlist_conf_var = tk.DoubleVar(value=WATCHLIST_PERSON_CONF)
        self.watchlist_conf_readout_var = tk.StringVar(value=f"{WATCHLIST_PERSON_CONF:.2f}")
        self.sentry_conf_var = tk.DoubleVar(value=SENTRY_PERSON_CONF)
        self.sentry_conf_readout_var = tk.StringVar(value=f"{SENTRY_PERSON_CONF:.2f}")

        slider_specs = [
            ("ArcFace Similarity Threshold (0.40–0.70):", 0.40, 0.70, self.threshold_var, self.threshold_readout_var, 5),
            ("Watchlist Person Confidence (0.30–0.90):", 0.30, 0.90, self.watchlist_conf_var, self.watchlist_conf_readout_var, 6),
            ("Sentry Person Confidence (0.40–0.95):", 0.40, 0.95, self.sentry_conf_var, self.sentry_conf_readout_var, 7),
        ]
        for lbl, lo, hi, var, readout_var, r_idx in slider_specs:
            tk.Label(
                wrapper,
                text=lbl,
                bg=BG_PANEL,
                fg=FG_TEXT,
                font=("Segoe UI", 10, "bold"),
            ).grid(row=r_idx, column=0, sticky="w", pady=6)

            s_wrap = tk.Frame(wrapper, bg=BG_PANEL)
            s_wrap.grid(row=r_idx, column=1, sticky="ew", padx=(14, 0), pady=6)

            ttk.Scale(
                s_wrap,
                from_=lo,
                to=hi,
                orient="horizontal",
                variable=var,
                command=lambda val, rv=readout_var: rv.set(f"{float(val):.2f}"),
            ).pack(side="left", fill="x", expand=True)

            tk.Label(
                s_wrap,
                textvariable=readout_var,
                bg=BG_CARD,
                fg=FG_TEXT,
                font=("Consolas", 10, "bold"),
                width=6,
                pady=3,
            ).pack(side="left", padx=(10, 0))

        # YOLO Input Size Dropdown
        tk.Label(
            wrapper,
            text="YOLO Input Size (imgsz):",
            bg=BG_PANEL,
            fg=FG_TEXT,
            font=("Segoe UI", 10, "bold"),
        ).grid(row=8, column=0, sticky="w", pady=6)

        yolo_wrap = tk.Frame(wrapper, bg=BG_PANEL)
        yolo_wrap.grid(row=8, column=1, columnspan=2, sticky="w", padx=(14, 0), pady=6)

        self.yolo_imgsz_var = tk.StringVar(value=str(YOLO_IMGSZ))
        ttk.Combobox(
            yolo_wrap,
            textvariable=self.yolo_imgsz_var,
            values=[str(v) for v in YOLO_IMGSZ_OPTIONS],
            state="readonly",
            width=8,
            font=("Segoe UI", 10),
        ).pack(side="left")

        tk.Label(
            yolo_wrap,
            text="416 improves curtain rejection at slightly higher CPU cost",
            bg=BG_PANEL,
            fg=FG_MUTED,
            font=("Segoe UI", 8),
        ).pack(side="left", padx=(10, 0))

        # Numeric detection, timing & enrollment quality settings
        numeric_specs = [
            ("Min Person Track Frames (1–15):", "min_track_frames_var", 9),
            ("Min Person Box Area (% of frame, 0.5–15.0):", "min_box_area_pct_var", 10),
            ("Non-Detection Hold Timer (seconds):", "hold_var", 11),
            ("Sentry Grace Window (seconds):", "grace_var", 12),
            ("Sentry Safe Pause Grace (seconds):", "safe_grace_var", 13),
            ("Pre-Roll Buffer (seconds):", "preroll_var", 14),
            ("Max Clip Length / Chunk (seconds):", "max_clip_var", 15),
            ("Enroll Min Sharpness (0–100, 0=off):", "min_sharpness_var", 16),
        ]
        self.min_track_frames_var = tk.StringVar()
        self.min_box_area_pct_var = tk.StringVar()
        self.hold_var = tk.StringVar()
        self.grace_var = tk.StringVar()
        self.safe_grace_var = tk.StringVar()
        self.preroll_var = tk.StringVar()
        self.max_clip_var = tk.StringVar()
        self.min_sharpness_var = tk.StringVar()

        for label_txt, attr_name, row_idx in numeric_specs:
            tk.Label(
                wrapper,
                text=label_txt,
                bg=BG_PANEL,
                fg=FG_TEXT,
                font=("Segoe UI", 10, "bold"),
            ).grid(row=row_idx, column=0, sticky="w", pady=5)

            tk.Entry(
                wrapper,
                textvariable=getattr(self, attr_name),
                width=14,
                bg=BG_INPUT,
                fg=FG_TEXT,
                insertbackground=FG_TEXT,
                relief="flat",
                highlightthickness=1,
                highlightbackground=BORDER_COLOR,
                font=("Segoe UI", 10),
            ).grid(row=row_idx, column=1, sticky="w", padx=(14, 0), ipady=4)

        # Sentry Safe-Pause & Audio Recording toggles
        self.sentry_pause_safe_var = tk.BooleanVar(value=True)
        tk.Checkbutton(
            wrapper,
            text="Pause Sentry recording & alerts while a SAFE person is present",
            variable=self.sentry_pause_safe_var,
            bg=BG_PANEL,
            fg=FG_TEXT,
            selectcolor=BG_INPUT,
            activebackground=BG_PANEL,
            activeforeground=FG_TEXT,
            font=("Segoe UI", 10, "bold"),
        ).grid(row=17, column=0, columnspan=3, sticky="w", pady=(8, 4))

        self.record_audio_var = tk.BooleanVar(value=True)
        tk.Checkbutton(
            wrapper,
            text="Record Microphone Audio in Video Alerts",
            variable=self.record_audio_var,
            bg=BG_PANEL,
            fg=FG_TEXT,
            selectcolor=BG_INPUT,
            activebackground=BG_PANEL,
            activeforeground=FG_TEXT,
            font=("Segoe UI", 10, "bold"),
        ).grid(row=18, column=0, columnspan=3, sticky="w", pady=(4, 8))

        tk.Button(
            wrapper,
            text="Save Settings",
            command=self._on_save_settings,
            bg=ACCENT_BLUE,
            fg="#ffffff",
            activebackground=ACCENT_BLUE_HOVER,
            activeforeground="#ffffff",
            relief="flat",
            padx=20,
            pady=8,
            font=("Segoe UI", 10, "bold"),
            cursor="hand2",
        ).grid(row=19, column=1, sticky="w", padx=(14, 0), pady=(12, 8))

        wrapper.columnconfigure(1, weight=1)

    # ------------------------------------------------------------------
    # Startup Diagnostics & Thread-Safe Logging
    # ------------------------------------------------------------------
    def _run_startup_check(self) -> None:
        ffmpeg_exe, ffmpeg_src = resolve_ffmpeg_exe()
        if ffmpeg_exe:
            msg_ff = f"Startup Check: FFmpeg ready ({ffmpeg_src}) -> {ffmpeg_exe}"
        else:
            msg_ff = (
                "Startup Check WARNING: FFmpeg not found on system PATH or imageio-ffmpeg. "
                "MP4 encoding requires ffmpeg."
            )
        print(msg_ff, flush=True)
        self.log_async(msg_ff)

        msg_cam = f"Startup Check: Opening local webcam index {CAMERA_INDEX} (CPU-only mode)."
        print(msg_cam, flush=True)
        self.log_async(msg_cam)

    def log_async(self, message: str) -> None:
        """Thread-safe log entry dispatch routed via root.after(0, ...)."""
        ts = datetime.now().strftime("%H:%M:%S")
        line = f"[{ts}] {message}\n"
        try:
            self.root.after(0, self._append_log_ui, line)
        except Exception:
            pass

    def _append_log_ui(self, line: str) -> None:
        if self._stop_event.is_set():
            return
        self._log_buffer.append(line)
        self._latest_log_line = line.strip()
        self.status_bar_log_var.set(self._latest_log_line)

        if self._console_visible:
            self.log_text.configure(state="normal")
            self.log_text.insert("end", line)
            line_count = int(self.log_text.index("end-1c").split(".")[0])
            if line_count > 300:
                self.log_text.delete("1.0", f"{line_count - 300}.0")
            self.log_text.see("end")
            self.log_text.configure(state="disabled")

    def _on_toggle_console(self) -> None:
        self._console_visible = not self._console_visible
        self._apply_console_visibility(persist=True)

    def _apply_console_visibility(self, persist: bool) -> None:
        self.video_card.pack_forget()
        self.status_bar_frame.pack_forget()
        self.log_card.pack_forget()

        if self._console_visible:
            self.console_toggle_btn.configure(text="Hide Console")
            self.log_text.configure(state="normal")
            self.log_text.delete("1.0", "end")
            if self._log_buffer:
                self.log_text.insert("end", "".join(self._log_buffer))
                self.log_text.see("end")
            self.log_text.configure(state="disabled")
            self.log_card.pack(side="bottom", fill="x")
            self.video_card.pack(fill="both", expand=True)
        else:
            self.console_toggle_btn.configure(text="Show Console")
            self.status_bar_frame.pack(side="bottom", fill="x")
            self.video_card.pack(fill="both", expand=True)

        if persist:
            self.config.update(show_console=self._console_visible)

    def _on_database_synced(self, people_count: int, emb_count: int) -> None:
        try:
            self.root.after(
                0,
                lambda: self.identity_badge_var.set(
                    f"Identities: {people_count} ({emb_count} embeddings)"
                ),
            )
        except Exception:
            pass

    # ------------------------------------------------------------------
    # Background Capture & Inference Loops
    # ------------------------------------------------------------------
    def _open_webcam(self) -> Optional[cv2.VideoCapture]:
        # Prefer DirectShow on Windows for faster camera open/release; request 1280x720
        backends = [cv2.CAP_DSHOW, cv2.CAP_ANY] if sys.platform.startswith("win") else [cv2.CAP_ANY]
        for backend in backends:
            cap = cv2.VideoCapture(CAMERA_INDEX, backend)
            if cap is not None and cap.isOpened():
                cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
                cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
                return cap
            if cap is not None:
                cap.release()
        return None

    def _camera_capture_loop(self) -> None:
        cap = self._open_webcam()
        if cap is None:
            self.log_async(f"ERROR: Could not open local webcam cv2.VideoCapture({CAMERA_INDEX}).")
            return

        self._cap = cap
        self._camera_ready = True
        actual_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
        actual_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
        if actual_w > 0 and actual_h > 0:
            msg = f"Webcam index {CAMERA_INDEX} opened at {actual_w}x{actual_h}."
            print(msg, flush=True)
            self.log_async(msg)
        else:
            self.log_async(f"Webcam index {CAMERA_INDEX} opened successfully.")

        logged_frame_res = actual_w > 0 and actual_h > 0

        fps_count = 0
        fps_window_start = time.monotonic()

        while not self._stop_event.is_set():
            ok, frame = cap.read()
            if not ok or frame is None:
                time.sleep(0.03)
                continue

            if not logged_frame_res:
                fh, fw = frame.shape[:2]
                msg = f"Webcam index {CAMERA_INDEX} opened at {fw}x{fh}."
                print(msg, flush=True)
                self.log_async(msg)
                logged_frame_res = True

            fps_count += 1
            now = time.monotonic()
            elapsed = now - fps_window_start
            if elapsed >= 0.5:
                with self._fps_lock:
                    self._cam_fps = fps_count / elapsed
                fps_count = 0
                fps_window_start = now

            with self._frame_lock:
                self._latest_raw_frame = frame

            if self._monitoring_event.is_set():
                self.recorder.push_frame(frame)

        cap.release()
        self._cap = None

    def _inference_loop(self) -> None:
        self.tracker.initialize_models()
        last_processed_ref: Optional[np.ndarray] = None
        inf_count = 0
        inf_window_start = time.monotonic()

        while not self._stop_event.is_set():
            if not self._monitoring_event.is_set():
                inf_count = 0
                inf_window_start = time.monotonic()
                with self._fps_lock:
                    self._inf_fps = 0.0
                time.sleep(0.05)
                continue

            with self._frame_lock:
                frame = self._latest_raw_frame

            if frame is None or frame is last_processed_ref:
                time.sleep(0.015)
                continue

            last_processed_ref = frame
            frame_copy = frame.copy()

            annotated, tracks = self.tracker.process_frame(frame_copy)

            if not self.tracker.is_enrolling:
                mode = str(self.config.get("mode", "watchlist"))
                self.recorder.update_state(mode, tracks)

            inf_count += 1
            now = time.monotonic()
            elapsed = now - inf_window_start
            if elapsed >= 0.5:
                with self._fps_lock:
                    self._inf_fps = inf_count / elapsed
                inf_count = 0
                inf_window_start = now

            with self._display_lock:
                self._latest_display_frame = annotated

    # ------------------------------------------------------------------
    # Main-Thread UI Refresh (30 FPS Canvas + Live Status Badges)
    # ------------------------------------------------------------------
    def _ui_refresh_tick(self) -> None:
        if self._stop_event.is_set():
            return

        # Refresh header mode & recorder status badge
        rec_status = self.recorder.get_status()
        self.rec_badge_var.set(rec_status.badge_text)
        if rec_status.state == "STOPPED":
            self.rec_badge_lbl.configure(bg="#7f1d1d", fg="#fecaca")
        elif rec_status.state == "SAFE_PAUSED":
            self.rec_badge_lbl.configure(bg="#0f766e", fg="#ffffff")
        elif rec_status.state == "CONFIRMED":
            self.rec_badge_lbl.configure(bg=COLOR_RED, fg="#ffffff")
        elif rec_status.state == "TENTATIVE":
            self.rec_badge_lbl.configure(bg=COLOR_YELLOW, fg="#111111")
        elif rec_status.state == "PAUSED":
            self.rec_badge_lbl.configure(bg=ACCENT_BLUE, fg="#ffffff")
        else:
            self.rec_badge_lbl.configure(bg=BG_CARD, fg=FG_MUTED)

        mode = rec_status.mode
        if mode == "watchlist":
            self.mode_badge_var.set("MODE: WATCHLIST")
            self.mode_badge_lbl.configure(bg=ACCENT_BLUE, fg="#ffffff")
        else:
            self.mode_badge_var.set("MODE: SENTRY")
            self.mode_badge_lbl.configure(bg=COLOR_ORANGE, fg="#111111")

        self.status_bar_state_var.set(f"{mode.upper()} | {rec_status.badge_text}")

        # Update Snap Current Angle & Cancel Scan button visibility during enrollment
        if self.tracker.is_enrolling:
            if not self.snap_angle_btn.winfo_ismapped():
                self.snap_angle_btn.pack(side="left", padx=(0, 8), after=self.enroll_btn)
            if not self.cancel_scan_btn.winfo_ismapped():
                self.cancel_scan_btn.pack(side="left", padx=(0, 8), after=self.snap_angle_btn)
        else:
            if self.snap_angle_btn.winfo_ismapped():
                self.snap_angle_btn.pack_forget()
            if self.cancel_scan_btn.winfo_ismapped():
                self.cancel_scan_btn.pack_forget()

        if not self._monitoring_event.is_set():
            self._photo_image = None
            self.video_label.configure(
                image="",
                text="Monitoring Stopped\n\nActive recording deleted. Click 'Start Monitoring' to resume.",
            )
        else:
            # Render latest annotated BGR frame -> RGB -> PhotoImage
            frame_to_show: Optional[np.ndarray] = None
            with self._display_lock:
                if self._latest_display_frame is not None:
                    frame_to_show = self._latest_display_frame
            if frame_to_show is None:
                with self._frame_lock:
                    if self._latest_raw_frame is not None:
                        frame_to_show = self._latest_raw_frame

            if frame_to_show is not None:
                self._render_video_frame(frame_to_show)

        self.root.after(33, self._ui_refresh_tick)

    def _render_video_frame(self, frame_bgr: np.ndarray) -> None:
        target_w = max(320, self.video_label.winfo_width())
        target_h = max(240, self.video_label.winfo_height())

        fh, fw = frame_bgr.shape[:2]
        scale = min(target_w / float(fw), target_h / float(fh))
        new_w = max(1, int(fw * scale))
        new_h = max(1, int(fh * scale))

        if new_w != fw or new_h != fh:
            resized = cv2.resize(frame_bgr, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
        else:
            resized = frame_bgr.copy()

        with self._fps_lock:
            inf_fps = self._inf_fps
            cam_fps = self._cam_fps

        fps_label = f"AI FPS: {inf_fps:.1f}  |  Cam FPS: {cam_fps:.1f}"
        (tw, th), baseline = cv2.getTextSize(fps_label, cv2.FONT_HERSHEY_SIMPLEX, 0.52, 1)
        pad_x, pad_y = 10, 6
        x1, y2 = 10, max(th + pad_y * 2 + 4, new_h - 10)
        x2, y1 = min(new_w - 4, x1 + tw + pad_x * 2), y2 - th - baseline - pad_y * 2

        overlay = resized.copy()
        cv2.rectangle(overlay, (x1, y1), (x2, y2), (15, 20, 28), -1)
        cv2.addWeighted(overlay, 0.72, resized, 0.28, 0, resized)
        cv2.rectangle(resized, (x1, y1), (x2, y2), (55, 72, 98), 1)
        cv2.putText(
            resized,
            fps_label,
            (x1 + pad_x, y2 - baseline - pad_y + 1),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.52,
            (110, 245, 160),
            1,
            cv2.LINE_AA,
        )

        rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)
        pil_img = Image.fromarray(rgb)
        photo = ImageTk.PhotoImage(image=pil_img)
        self._photo_image = photo
        self.video_label.configure(image=photo, text="")

    # ------------------------------------------------------------------
    # GUI Actions: Tab 1 (Monitor & Enrollment)
    # ------------------------------------------------------------------
    def _on_toggle_monitoring(self) -> None:
        if self._monitoring_event.is_set():
            if self.tracker.is_enrolling:
                self.tracker.cancel_enrollment()
                self.recorder.set_paused(False)
            self._monitoring_event.clear()
            self.recorder.set_monitoring_active(False)
            self.tracker.reset_tracks()
            with self._display_lock:
                self._latest_display_frame = None
            self.toggle_monitor_btn.configure(
                text="Start Monitoring",
                bg=COLOR_GREEN,
                fg="#09150d",
                activebackground="#16a34a",
                activeforeground="#ffffff",
            )
        else:
            self.tracker.reset_tracks()
            with self._display_lock:
                self._latest_display_frame = None
            self.recorder.set_monitoring_active(True)
            self._monitoring_event.set()
            self.toggle_monitor_btn.configure(
                text="Stop Monitoring",
                bg=COLOR_RED,
                fg="#ffffff",
                activebackground="#dc2626",
                activeforeground="#ffffff",
            )

    def _on_mode_changed(self) -> None:
        new_mode = self.mode_var.get()
        self.config.update(mode=new_mode)
        self.tracker.reset_tracks()
        if self._monitoring_event.is_set():
            self.recorder.reset_on_mode_change(new_mode)
        self.log_async(f"Switched operating mode to '{new_mode.upper()}'.")

    def _on_start_faceid_enroll(self) -> None:
        if not self._monitoring_event.is_set():
            messagebox.showinfo(
                "Monitoring Stopped",
                "Click 'Start Monitoring' first to run a live FaceID scan.",
                parent=self.root,
            )
            return
        if self.tracker.is_enrolling:
            return
        if not self._camera_ready:
            messagebox.showwarning("Webcam Not Ready", "Wait for webcam index 0 to initialize.")
            return

        default_msg = str(self.config.get("default_alert_message", ""))
        custom_msgs = dict(self.config.get("custom_messages", {}) or {})
        existing_names = self.database.list_identities()
        dlg = EnrollPersonDialog(
            self.root,
            title="1-Go 3-Angle FaceID Enrollment",
            default_msg_hint=default_msg,
            existing_names=existing_names,
            existing_custom_messages=custom_msgs,
        )
        self.root.wait_window(dlg)
        if dlg.result is None:
            return

        person_name, custom_msg = dlg.result
        self.recorder.set_paused(True)
        self.log_async(
            f"Starting 1-Go FaceID Scan for '{person_name}' "
            "(YOLO11n paused; sequential Front -> Left -> Right burst capture)."
        )

        def _on_ready_for_review(shots_list: list[CapturedAngle]) -> None:
            self.root.after(
                0,
                lambda: self._open_faceid_review_dialog(
                    person_name=person_name,
                    custom_msg=custom_msg,
                    shots_list=shots_list,
                ),
            )

        self.tracker.start_enrollment(
            person_name=person_name,
            custom_message=custom_msg,
            on_ready_for_review=_on_ready_for_review,
        )

    def _open_faceid_review_dialog(
        self,
        person_name: str,
        custom_msg: Optional[str],
        shots_list: list[CapturedAngle],
    ) -> None:
        if self._stop_event.is_set() or not self.tracker.is_enrolling:
            return
        if self._active_review_dialog is not None:
            return

        min_sharp = float(self.config.get("enroll_min_sharpness", ENROLL_MIN_SHARPNESS))
        review_dlg = FaceReviewDialog(
            self.root,
            person_name=person_name,
            shots=shots_list,
            min_sharpness=min_sharp,
            on_delete_shot=self.tracker.delete_enrollment_shot,
        )
        self._active_review_dialog = review_dlg
        self.root.wait_window(review_dlg)
        self._active_review_dialog = None

        if self._stop_event.is_set():
            return

        action, target_shot_id = review_dlg.action
        if action == "save":
            # Read remaining shots after any in-dialog deletions
            kept_shots = list(review_dlg._shots)
            if not kept_shots:
                self.tracker.cancel_enrollment()
                self.tracker.reset_tracks()
                self.recorder.set_paused(False)
                self.log_async(f"FaceID save skipped for '{person_name}' — no shots kept.")
                return

            self.log_async(f"Saving {len(kept_shots)} FaceID shot(s) for '{person_name}'...")

            def _save_worker() -> None:
                shot_pairs = [(s.angle, s.frame_bgr) for s in kept_shots]
                ok, msg = self.database.save_enrolled_angles(
                    person_name,
                    shot_pairs,
                    custom_msg,
                )

                def _done_ui() -> None:
                    self.tracker.clear_enrollment()
                    self.tracker.reset_tracks()
                    self.recorder.set_paused(False)
                    if ok:
                        self.log_async(f"FaceID Enrollment SUCCESS: {msg}")
                        messagebox.showinfo("Enrollment Complete", msg, parent=self.root)
                    else:
                        self.log_async(f"FaceID Enrollment FAILED: {msg}")
                        messagebox.showerror("Enrollment Failed", msg, parent=self.root)

                if not self._stop_event.is_set():
                    self.root.after(0, _done_ui)

            threading.Thread(
                target=_save_worker,
                name="Sentra-SaveProfile",
                daemon=True,
            ).start()
        elif action == "extended":
            self.tracker.start_extended_enrollment_scan()
            self.log_async(
                f"Continuing Extended 180d Scan for '{person_name}' "
                "(Slight Up -> Slight Down -> Far Left -> Far Right)."
            )
        elif action == "add_pass":
            self.tracker.start_additional_enrollment_pass()
            self.log_async(
                f"Adding extra FaceID pass for '{person_name}' "
                "(capture glasses on/off or alternate lighting)."
            )
        elif action == "retake_shot" and target_shot_id is not None:
            self.tracker.retake_enrollment_shot(target_shot_id)
            self.log_async(f"Retaking shot #{target_shot_id} for '{person_name}'...")
        elif action == "retake_all":
            self.tracker.retake_all_enrollment()
            self.log_async(f"Restarting full FaceID scan for '{person_name}'...")
        else:
            self.tracker.cancel_enrollment()
            self.tracker.reset_tracks()
            self.recorder.set_paused(False)
            self.log_async(f"FaceID enrollment cancelled for '{person_name}' — nothing saved.")

    def _on_snap_current_angle(self) -> None:
        if not self.tracker.is_enrolling:
            return
        self.tracker.snap_current_enrollment_angle()
        self.log_async("Manual snap requested for current FaceID angle.")

    def _on_cancel_faceid_enroll(self) -> None:
        if self._active_review_dialog is not None:
            try:
                self._active_review_dialog.destroy()
            except Exception:
                pass
            self._active_review_dialog = None
        self.tracker.cancel_enrollment()
        self.recorder.set_paused(False)
        self.tracker.reset_tracks()
        self.log_async("1-Go FaceID Scan cancelled by user.")

    def _on_enroll_from_file(self) -> None:
        default_msg = str(self.config.get("default_alert_message", ""))
        custom_msgs = dict(self.config.get("custom_messages", {}) or {})
        existing_names = self.database.list_identities()
        dlg = EnrollPersonDialog(
            self.root,
            title="Enroll from Image File(s)",
            default_msg_hint=default_msg,
            existing_names=existing_names,
            existing_custom_messages=custom_msgs,
        )
        self.root.wait_window(dlg)
        if dlg.result is None:
            return

        person_name, custom_msg = dlg.result
        img_paths = filedialog.askopenfilenames(
            parent=self.root,
            title=f"Select Face Image(s) for {person_name}",
            filetypes=[
                ("Image Files", "*.jpg *.jpeg *.png *.bmp *.webp"),
                ("All Files", "*.*"),
            ],
        )
        if not img_paths:
            return

        self.log_async(f"Enrolling '{person_name}' from {len(img_paths)} selected file(s)...")

        def _worker() -> None:
            ok, msg, _saved, _skipped = self.database.enroll_from_image_files(
                raw_name=person_name,
                image_paths=list(img_paths),
                custom_message=custom_msg,
            )

            def _done_ui() -> None:
                if ok:
                    self.log_async(f"Image Enrollment SUCCESS: {msg}")
                    messagebox.showinfo("Enrollment Complete", msg, parent=self.root)
                else:
                    self.log_async(f"Image Enrollment FAILED: {msg}")
                    messagebox.showerror("Enrollment Failed", msg, parent=self.root)

            self.root.after(0, _done_ui)

        threading.Thread(target=_worker, name="Sentra-FileEnroll", daemon=True).start()

    def _on_open_faces_folder(self) -> None:
        KNOWN_FACES_DIR.mkdir(parents=True, exist_ok=True)
        try:
            if hasattr(os, "startfile"):
                os.startfile(str(KNOWN_FACES_DIR))  # type: ignore[attr-defined]
            else:
                messagebox.showinfo("Faces Folder", str(KNOWN_FACES_DIR), parent=self.root)
        except Exception as exc:
            messagebox.showerror("Error", f"Could not open folder: {exc}", parent=self.root)

    # ------------------------------------------------------------------
    # GUI Actions: Tab 2 (Recipients)
    # ------------------------------------------------------------------
    def _refresh_recipients_tree(self) -> None:
        for item in self.recipients_tree.get_children():
            self.recipients_tree.delete(item)

        recipients = self.config.get("recipients", [])
        for idx, rec in enumerate(recipients):
            label = rec.get("label") or "Recipient"
            phone = rec.get("phone") or ""
            status = "Enabled" if rec.get("enabled", True) else "Disabled"
            self.recipients_tree.insert("", "end", iid=str(idx), values=(label, phone, status))

    def _on_add_recipient(self) -> None:
        phone = sanitize_phone_display(self.new_phone_var.get())
        label = self.new_label_var.get().strip() or "WhatsApp Contact"

        if not PHONE_VALIDATE_RE.match(phone):
            messagebox.showwarning(
                "Invalid Phone Number",
                "Enter a valid phone number in +CountryCode format (e.g. +923001234567).",
                parent=self.root,
            )
            return

        recipients = list(self.config.get("recipients", []))
        if any(r.get("phone") == phone for r in recipients):
            messagebox.showinfo("Duplicate", f"{phone} is already in the recipients list.", parent=self.root)
            return

        recipients.append({"phone": phone, "label": label, "enabled": True})
        self.config.update(recipients=recipients)
        self.new_phone_var.set("")
        self.new_label_var.set("")
        self._refresh_recipients_tree()
        self.log_async(f"Added WhatsApp recipient: {label} ({phone}).")

    def _on_toggle_recipient(self) -> None:
        sel = self.recipients_tree.selection()
        if not sel:
            return
        idx = int(sel[0])
        recipients = list(self.config.get("recipients", []))
        if 0 <= idx < len(recipients):
            recipients[idx]["enabled"] = not recipients[idx].get("enabled", True)
            self.config.update(recipients=recipients)
            self._refresh_recipients_tree()
            state_str = "Enabled" if recipients[idx]["enabled"] else "Disabled"
            self.log_async(f"Recipient {recipients[idx]['phone']} -> {state_str}.")

    def _on_remove_recipient(self) -> None:
        sel = self.recipients_tree.selection()
        if not sel:
            return
        idx = int(sel[0])
        recipients = list(self.config.get("recipients", []))
        if 0 <= idx < len(recipients):
            removed = recipients.pop(idx)
            self.config.update(recipients=recipients)
            self._refresh_recipients_tree()
            self.log_async(f"Removed WhatsApp recipient: {removed.get('phone')}.")

    def _on_send_test_alert(self) -> None:
        ok, msg = self.recorder.trigger_test_video_alert(duration_seconds=3.0)
        if ok:
            self.log_async(msg)
        else:
            messagebox.showwarning("Test Video Alert", msg, parent=self.root)

    # ------------------------------------------------------------------
    # GUI Actions: Tab 3 (Settings)
    # ------------------------------------------------------------------
    def _toggle_token_visibility(self) -> None:
        self.meta_token_entry.configure(show="" if self.show_token_var.get() else "*")

    def _load_settings_into_ui(self) -> None:
        snap = self.config.get_snapshot()
        self.default_msg_var.set(str(snap.get("default_alert_message", "")))
        self.meta_token_var.set(str(snap.get("meta_access_token", "")))
        self.meta_phone_id_var.set(str(snap.get("meta_phone_number_id", "1550573138130851")))

        thresh = float(snap.get("similarity_threshold", 0.50))
        self.threshold_var.set(thresh)
        self.threshold_readout_var.set(f"{thresh:.2f}")

        w_conf = float(snap.get("watchlist_person_conf", WATCHLIST_PERSON_CONF))
        self.watchlist_conf_var.set(w_conf)
        self.watchlist_conf_readout_var.set(f"{w_conf:.2f}")

        s_conf = float(snap.get("sentry_person_conf", SENTRY_PERSON_CONF))
        self.sentry_conf_var.set(s_conf)
        self.sentry_conf_readout_var.set(f"{s_conf:.2f}")

        imgsz = int(snap.get("yolo_imgsz", YOLO_IMGSZ))
        if imgsz not in YOLO_IMGSZ_OPTIONS:
            imgsz = YOLO_IMGSZ
        self.yolo_imgsz_var.set(str(imgsz))

        self.min_track_frames_var.set(str(int(snap.get("min_person_track_frames", MIN_PERSON_TRACK_FRAMES))))
        area_pct = float(snap.get("min_person_box_area_ratio", MIN_PERSON_BOX_AREA_RATIO)) * 100.0
        self.min_box_area_pct_var.set(f"{area_pct:.1f}")
        self.hold_var.set(str(snap.get("hold_seconds", 10.0)))
        self.grace_var.set(str(snap.get("sentry_grace_seconds", 2.0)))
        self.safe_grace_var.set(str(snap.get("sentry_safe_grace_seconds", 3.0)))
        self.preroll_var.set(str(snap.get("preroll_seconds", 3.0)))
        self.max_clip_var.set(str(snap.get("max_clip_seconds", 60.0)))
        self.min_sharpness_var.set(str(snap.get("enroll_min_sharpness", ENROLL_MIN_SHARPNESS)))
        self.sentry_pause_safe_var.set(bool(snap.get("sentry_pause_when_safe_present", True)))
        self.record_audio_var.set(bool(snap.get("record_audio", True)))

    def _on_save_settings(self) -> None:
        try:
            threshold = max(0.40, min(0.70, round(float(self.threshold_var.get()), 2)))
            watchlist_conf = max(0.30, min(0.90, round(float(self.watchlist_conf_var.get()), 2)))
            sentry_conf = max(0.40, min(0.95, round(float(self.sentry_conf_var.get()), 2)))
            yolo_imgsz = int(self.yolo_imgsz_var.get())
            if yolo_imgsz not in YOLO_IMGSZ_OPTIONS:
                yolo_imgsz = YOLO_IMGSZ
            min_track_frames = max(1, min(15, int(float(self.min_track_frames_var.get()))))
            min_box_area_pct = max(0.5, min(15.0, float(self.min_box_area_pct_var.get())))
            hold_secs = max(1.0, float(self.hold_var.get()))
            grace_secs = max(0.2, float(self.grace_var.get()))
            safe_grace_secs = max(0.0, float(self.safe_grace_var.get()))
            preroll_secs = max(0.0, float(self.preroll_var.get()))
            max_clip_secs = max(10.0, float(self.max_clip_var.get()))
            min_sharpness = max(0.0, min(100.0, float(self.min_sharpness_var.get())))
        except ValueError:
            messagebox.showerror(
                "Invalid Input",
                "Detection, timing, and sharpness controls must be valid numbers.",
                parent=self.root,
            )
            return

        default_msg = self.default_msg_var.get().strip()
        if not default_msg:
            messagebox.showwarning(
                "Empty Default Message",
                "Default alert message cannot be empty.",
                parent=self.root,
            )
            return

        pause_safe = bool(self.sentry_pause_safe_var.get())
        record_audio = bool(self.record_audio_var.get())

        self.config.update(
            default_alert_message=default_msg,
            meta_access_token=self.meta_token_var.get().strip(),
            meta_phone_number_id=self.meta_phone_id_var.get().strip(),
            similarity_threshold=threshold,
            watchlist_person_conf=watchlist_conf,
            sentry_person_conf=sentry_conf,
            yolo_imgsz=yolo_imgsz,
            min_person_track_frames=min_track_frames,
            min_person_box_area_ratio=round(min_box_area_pct / 100.0, 4),
            hold_seconds=hold_secs,
            sentry_grace_seconds=grace_secs,
            sentry_pause_when_safe_present=pause_safe,
            sentry_safe_grace_seconds=safe_grace_secs,
            preroll_seconds=preroll_secs,
            max_clip_seconds=max_clip_secs,
            enroll_min_sharpness=min_sharpness,
            record_audio=record_audio,
        )
        self.recorder.sync_audio_stream()
        self.threshold_readout_var.set(f"{threshold:.2f}")
        self.watchlist_conf_readout_var.set(f"{watchlist_conf:.2f}")
        self.sentry_conf_readout_var.set(f"{sentry_conf:.2f}")
        self.min_track_frames_var.set(str(min_track_frames))
        self.min_box_area_pct_var.set(f"{min_box_area_pct:.1f}")
        self.safe_grace_var.set(f"{safe_grace_secs:.1f}")
        self.min_sharpness_var.set(f"{min_sharpness:.1f}")
        self.log_async(
            f"Settings saved (sim={threshold:.2f}, watchlist_conf={watchlist_conf:.2f}, "
            f"sentry_conf={sentry_conf:.2f}, imgsz={yolo_imgsz}, min_frames={min_track_frames}, "
            f"safe_pause={pause_safe}, safe_grace={safe_grace_secs:.1f}s, audio={record_audio}, "
            f"min_sharp={min_sharpness:.1f})."
        )
        messagebox.showinfo("Settings Saved", "Configuration saved to sentra_config.json.", parent=self.root)

    # ------------------------------------------------------------------
    # Clean Shutdown
    # ------------------------------------------------------------------
    def on_close(self) -> None:
        if self._stop_event.is_set():
            return
        self._stop_event.set()

        if self._active_review_dialog is not None:
            try:
                self._active_review_dialog.destroy()
            except Exception:
                pass
            self._active_review_dialog = None
        self.tracker.cancel_enrollment()
        self.recorder.set_paused(False)

        if self._capture_thread.is_alive():
            self._capture_thread.join(timeout=2.5)
        if self._inference_thread.is_alive():
            self._inference_thread.join(timeout=2.5)

        self.database.stop_auto_sync()
        self.recorder.stop()
        self.notifier.stop()

        if self._cap is not None:
            try:
                self._cap.release()
            except Exception:
                pass

        self.root.destroy()


def main() -> None:
    root = tk.Tk()
    SentraApp(root)
    root.mainloop()


if __name__ == "__main__":
    main()
