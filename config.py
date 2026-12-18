"""
config.py — Sentra configuration, directory management, and JSON persistence.

Manages directory creation (known_faces/, recordings/), atomic JSON configuration
persistence (sentra_config.json), default surveillance parameters, and system
capability helpers (FFmpeg executable discovery and person name sanitization).
"""

from __future__ import annotations

import copy
import json
import os
import re
import shutil
import threading
from pathlib import Path
from typing import Any, Callable, Optional

APP_TITLE = "Sentra — Identity-Aware Surveillance & Intruder Tracking System"

BASE_DIR = Path(__file__).resolve().parent
KNOWN_FACES_DIR = BASE_DIR / "known_faces"
RECORDINGS_DIR = BASE_DIR / "recordings"
CONFIG_PATH = BASE_DIR / "sentra_config.json"

# Meta WhatsApp Cloud API v25.0
META_API_VERSION = "v25.0"
META_GRAPH_BASE_URL = f"https://graph.facebook.com/{META_API_VERSION}"
META_MAX_VIDEO_MB = 15.5
META_MAX_VIDEO_BYTES = int(META_MAX_VIDEO_MB * 1024 * 1024)
META_HARD_LIMIT_BYTES = 16 * 1024 * 1024

# Video & tracking defaults optimized for CPU-only Windows 11
CAMERA_INDEX = 0
YOLO_MODEL_NAME = "yolo11n.pt"
YOLO_IMGSZ = 320
YOLO_IMGSZ_OPTIONS = (320, 416, 480)
WATCHLIST_PERSON_CONF = 0.50
SENTRY_PERSON_CONF = 0.70
MIN_PERSON_TRACK_FRAMES = 4
MIN_PERSON_BOX_AREA_RATIO = 0.02

INSIGHTFACE_MODEL_NAME = "buffalo_l"
INSIGHTFACE_DET_SIZE = (320, 320)
INSIGHTFACE_ALLOWED_MODULES = ("detection", "recognition", "landmark_3d_68")
ARCFACE_THROTTLE_SECONDS = 0.35
ID_SWAP_IOU_THRESHOLD = 0.35
FOLDER_SYNC_INTERVAL_SECONDS = 2.0
ENROLL_DEBOUNCE_SECONDS = 0.55

# 1-Go FaceID FIQA & burst defaults (CPU-optimized)
ENROLL_MIN_FACE_PX = 120
ENROLL_MIN_DET_SCORE = 0.70
ENROLL_MIN_LUMA = 55.0
ENROLL_MAX_LUMA = 215.0
ENROLL_MIN_SHARPNESS = 10.0
ENROLL_MAX_CENTER_SHIFT_PX = 12.0
ENROLL_BURST_SECONDS = 1.2

DEFAULT_MESSAGE_TEMPLATE = (
    "SENTRA ALERT [{mode}]: {name} detected at {time} "
    "(confidence: {confidence}, duration: {duration}s)."
)

DEFAULT_CONFIG: dict[str, Any] = {
    "mode": "watchlist",  # "watchlist" | "sentry"
    "similarity_threshold": 0.50,
    "watchlist_person_conf": WATCHLIST_PERSON_CONF,
    "sentry_person_conf": SENTRY_PERSON_CONF,
    "min_person_track_frames": MIN_PERSON_TRACK_FRAMES,
    "min_person_box_area_ratio": MIN_PERSON_BOX_AREA_RATIO,
    "yolo_imgsz": YOLO_IMGSZ,
    "hold_seconds": 10.0,
    "sentry_grace_seconds": 2.0,
    "sentry_pause_when_safe_present": True,
    "sentry_safe_grace_seconds": 3.0,
    "preroll_seconds": 3.0,
    "max_clip_seconds": 60.0,
    "target_fps": 14.0,
    "record_audio": True,
    "show_console": False,
    "enroll_min_face_px": ENROLL_MIN_FACE_PX,
    "enroll_min_det_score": ENROLL_MIN_DET_SCORE,
    "enroll_min_luma": ENROLL_MIN_LUMA,
    "enroll_max_luma": ENROLL_MAX_LUMA,
    "enroll_min_sharpness": ENROLL_MIN_SHARPNESS,
    "enroll_max_center_shift_px": ENROLL_MAX_CENTER_SHIFT_PX,
    "enroll_burst_seconds": ENROLL_BURST_SECONDS,
    "default_alert_message": DEFAULT_MESSAGE_TEMPLATE,
    "custom_messages": {},
    "meta_access_token": "",
    "meta_phone_number_id": "1550573138130851",
    "recipients": [],
}

_INVALID_FILENAME_CHARS_RE = re.compile(r'[<>:"/\\|?*\x00-\x1f]')


def ensure_directories() -> None:
    """Create required application directories if they do not exist."""
    KNOWN_FACES_DIR.mkdir(parents=True, exist_ok=True)
    RECORDINGS_DIR.mkdir(parents=True, exist_ok=True)


def sanitize_person_name(raw_name: str) -> str:
    """
    Sanitize a person's name into a safe Windows folder name.

    Returns an empty string if the input yields no usable characters.
    """
    cleaned = _INVALID_FILENAME_CHARS_RE.sub("_", (raw_name or "").strip())
    cleaned = re.sub(r"\s+", " ", cleaned).strip(" .")
    if cleaned in ("", ".", ".."):
        return ""
    return cleaned[:64]


def sanitize_phone_display(raw_phone: str) -> str:
    """Normalize a WhatsApp phone number to +CountryCodeDigits display format."""
    digits = re.sub(r"[^\d]", "", raw_phone or "")
    if not digits:
        return ""
    return f"+{digits}"


def phone_to_meta_wa_id(phone: str) -> str:
    """Convert a phone string to Meta Cloud API digit-only recipient format."""
    return re.sub(r"[^\d]", "", phone or "")


def resolve_ffmpeg_exe() -> tuple[Optional[str], str]:
    """
    Locate FFmpeg executable.

    Prefers system FFmpeg on PATH (shutil.which("ffmpeg")), falling back to
    imageio_ffmpeg.get_ffmpeg_exe() for zero-setup Windows execution.
    """
    sys_ffmpeg = shutil.which("ffmpeg")
    if sys_ffmpeg:
        return sys_ffmpeg, "system PATH"

    try:
        import imageio_ffmpeg  # type: ignore

        bundled = imageio_ffmpeg.get_ffmpeg_exe()
        if bundled and Path(bundled).exists():
            return bundled, "imageio-ffmpeg"
    except Exception:
        pass

    return None, "unavailable"


class ConfigManager:
    """Thread-safe JSON configuration manager backed by sentra_config.json."""

    def __init__(self, config_path: Path = CONFIG_PATH) -> None:
        self._path = Path(config_path)
        self._lock = threading.RLock()
        self._data: dict[str, Any] = copy.deepcopy(DEFAULT_CONFIG)
        ensure_directories()
        self.load()

    def load(self) -> dict[str, Any]:
        """Load configuration from disk, merging missing keys from DEFAULT_CONFIG."""
        with self._lock:
            merged = copy.deepcopy(DEFAULT_CONFIG)
            if self._path.exists():
                try:
                    raw = json.loads(self._path.read_text(encoding="utf-8"))
                    if isinstance(raw, dict):
                        for key, val in raw.items():
                            if key in merged:
                                merged[key] = val
                except Exception:
                    # Keep defaults if config JSON is corrupted rather than crashing
                    pass

            # Ensure nested container types stay valid
            if not isinstance(merged.get("custom_messages"), dict):
                merged["custom_messages"] = {}
            if not isinstance(merged.get("recipients"), list):
                merged["recipients"] = []
            if merged.get("mode") not in ("watchlist", "sentry"):
                merged["mode"] = "watchlist"
            if merged.get("yolo_imgsz") not in YOLO_IMGSZ_OPTIONS:
                merged["yolo_imgsz"] = YOLO_IMGSZ
            merged["show_console"] = bool(merged.get("show_console", False))
            merged["sentry_pause_when_safe_present"] = bool(
                merged.get("sentry_pause_when_safe_present", True)
            )
            merged["record_audio"] = bool(merged.get("record_audio", True))

            self._data = merged
            if not self._path.exists():
                self._save_locked()
            return copy.deepcopy(self._data)

    def save(self) -> None:
        """Persist current configuration atomically to disk."""
        with self._lock:
            self._save_locked()

    def _save_locked(self) -> None:
        tmp_path = self._path.with_suffix(".json.tmp")
        payload = json.dumps(self._data, indent=2, ensure_ascii=False)
        tmp_path.write_text(payload, encoding="utf-8")
        os.replace(tmp_path, self._path)

    def get_snapshot(self) -> dict[str, Any]:
        """Return a thread-safe deep copy of the full configuration."""
        with self._lock:
            return copy.deepcopy(self._data)

    def get(self, key: str, default: Any = None) -> Any:
        """Return a single configuration value safely."""
        with self._lock:
            return copy.deepcopy(self._data.get(key, default))

    def update(self, **kwargs: Any) -> dict[str, Any]:
        """Update one or more configuration keys and persist immediately."""
        with self._lock:
            for key, value in kwargs.items():
                self._data[key] = copy.deepcopy(value)
            self._save_locked()
            return copy.deepcopy(self._data)

    def get_alert_template(self, person_name: Optional[str]) -> str:
        """Return a person's custom message template or fall back to the global default."""
        with self._lock:
            if person_name:
                custom = self._data.get("custom_messages", {}).get(person_name, "")
                if isinstance(custom, str) and custom.strip():
                    return custom.strip()
            default_msg = self._data.get("default_alert_message", DEFAULT_MESSAGE_TEMPLATE)
            return str(default_msg or DEFAULT_MESSAGE_TEMPLATE)

    def set_custom_message(self, person_name: str, message: Optional[str]) -> None:
        """Set or clear a person-specific alert template."""
        with self._lock:
            custom_map = self._data.setdefault("custom_messages", {})
            if message and message.strip():
                custom_map[person_name] = message.strip()
            else:
                custom_map.pop(person_name, None)
            self._save_locked()

    def prune_orphaned_custom_messages(
        self,
        active_names: set[str],
        on_pruned: Optional[Callable[[list[str]], None]] = None,
    ) -> list[str]:
        """Remove custom message entries whose person folders no longer exist."""
        with self._lock:
            custom_map = self._data.get("custom_messages", {})
            orphaned = [name for name in list(custom_map.keys()) if name not in active_names]
            if not orphaned:
                return []
            for name in orphaned:
                custom_map.pop(name, None)
            self._save_locked()

        if on_pruned:
            on_pruned(orphaned)
        return orphaned

    def get_enabled_recipients(self) -> list[dict[str, Any]]:
        """Return a list of enabled WhatsApp recipient dicts."""
        with self._lock:
            return [
                copy.deepcopy(r)
                for r in self._data.get("recipients", [])
                if isinstance(r, dict) and r.get("enabled", True) and r.get("phone")
            ]
