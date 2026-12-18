"""
recorder.py — Pre-roll ring buffer, dual-mode recording state machine, and H.264 encoder.

Handles:
- Rolling RAM pre-roll deque (default 3s * target FPS)
- Mode 1 ("watchlist"): Trigger on TARGET, 10s hold countdown, finalize & send
- Mode 2 ("sentry"): Tentative clip on UNKNOWN, instant scrap if verified SAFE with
  no remaining UNKNOWN tracks, promotion to CONFIRMED past grace window (default 2.0s),
  10s hold countdown on UNKNOWN non-detection
- Shared 60-second chunk rollover
- Background FFmpeg H.264 MP4 encoding (max width 640px, 12-15 FPS, CRF 28 with
  automatic CRF 34 re-encode if output exceeds 15.5 MB)
"""

from __future__ import annotations

import os
import queue
import subprocess
import threading
import time
import wave
from collections import deque
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Callable, Optional

import cv2
import numpy as np

from config import (
    META_MAX_VIDEO_BYTES,
    RECORDINGS_DIR,
    ConfigManager,
    resolve_ffmpeg_exe,
)
from notifier import WhatsAppNotifier, format_alert_caption


def _resize_for_storage(frame_bgr: np.ndarray, max_width: int = 640) -> np.ndarray:
    """Downscale frame to max_width keeping aspect ratio and even dimensions for yuv420p."""
    h, w = frame_bgr.shape[:2]
    if w > max_width:
        scale = max_width / float(w)
        new_w = max_width
        new_h = max(2, int(round(h * scale)))
    else:
        new_w = w
        new_h = h

    # libx264 + yuv420p requires even width and height
    new_w -= new_w % 2
    new_h -= new_h % 2
    new_w = max(2, new_w)
    new_h = max(2, new_h)

    if new_w != w or new_h != h:
        return cv2.resize(frame_bgr, (new_w, new_h), interpolation=cv2.INTER_AREA)
    return frame_bgr


def _encode_jpeg_bytes(frame_bgr: np.ndarray) -> Optional[bytes]:
    """Compress a BGR frame into immutable JPEG bytes to minimize RAM usage."""
    resized = _resize_for_storage(frame_bgr, max_width=640)
    ok, buf = cv2.imencode(".jpg", resized, [cv2.IMWRITE_JPEG_QUALITY, 90])
    if not ok:
        return None
    return buf.tobytes()


def _decode_jpeg_bytes(payload: bytes) -> Optional[np.ndarray]:
    arr = np.frombuffer(payload, dtype=np.uint8)
    return cv2.imdecode(arr, cv2.IMREAD_COLOR)


@dataclass
class BufferedFrame:
    timestamp: float
    jpeg_bytes: bytes
    width: int
    height: int


@dataclass
class EncodeJob:
    frames: list[BufferedFrame]
    mode: str
    person_names: list[str]
    best_confidence: float
    duration_seconds: float
    started_at: datetime
    chunk_index: int
    is_test: bool = False
    epoch: int = 0
    audio_pcm: bytes = b""
    audio_sample_rate: int = 44100


@dataclass
class RecorderStatus:
    state: str  # "IDLE" | "TENTATIVE" | "CONFIRMED" | "PAUSED" | "SAFE_PAUSED" | "STOPPED"
    mode: str
    hold_remaining: float
    grace_elapsed: float
    grace_target: float
    clip_elapsed: float
    chunk_index: int
    preroll_frames: int
    active_frames: int
    badge_text: str


class AudioRingBuffer:
    """
    Background microphone capture using sounddevice + RAM pre-roll ring buffer.

    Falls back gracefully to video-only if record_audio is False, sounddevice
    is missing, or no audio input device is accessible.
    """

    def __init__(
        self,
        config: ConfigManager,
        log_callback: Optional[Callable[[str], None]] = None,
    ) -> None:
        self._config = config
        self._log_cb = log_callback
        self._lock = threading.Lock()
        self._stream: Any = None
        self._sample_rate: int = 44100
        self._warning_logged: bool = False
        self._active_logged: bool = False

        self._preroll: deque[tuple[float, bytes]] = deque()
        self._clip_active: bool = False
        self._clip_chunks: list[bytes] = []
        self._test_active: bool = False
        self._test_chunks: list[bytes] = []

    def _log(self, msg: str) -> None:
        if self._log_cb:
            self._log_cb(msg)

    def sync_with_config(self) -> None:
        """Start or stop the sounddevice InputStream based on record_audio config."""
        enabled = bool(self._config.get("record_audio", True))
        if not enabled:
            self.stop_stream(clear_buffers=True)
            self._warning_logged = False
            self._active_logged = False
            return

        if self._stream is not None:
            return

        try:
            import sounddevice as sd  # type: ignore
        except Exception as exc:
            if not self._warning_logged:
                self._warning_logged = True
                self._log(
                    f"Audio WARNING: sounddevice unavailable ({exc}) — continuing video-only."
                )
            return

        candidate_rates = [44100, 16000]
        try:
            dev_info = sd.query_devices(kind="input")
            default_sr = int(round(float(dev_info.get("default_samplerate", 44100))))
            if default_sr not in candidate_rates and default_sr >= 8000:
                candidate_rates.insert(1, default_sr)
        except Exception:
            pass

        last_err: Optional[Exception] = None
        for sr in candidate_rates:
            try:
                stream = sd.InputStream(
                    samplerate=sr,
                    channels=1,
                    dtype="int16",
                    callback=self._on_audio_frames,
                )
                stream.start()
                with self._lock:
                    self._stream = stream
                    self._sample_rate = sr
                if not self._active_logged:
                    self._active_logged = True
                    self._warning_logged = False
                    self._log(f"Microphone audio capture active ({sr} Hz, mono 16-bit PCM).")
                return
            except Exception as exc:
                last_err = exc

        if not self._warning_logged:
            self._warning_logged = True
            self._log(
                f"Audio WARNING: Could not open microphone ({last_err}) — continuing video-only."
            )

    def stop_stream(self, clear_buffers: bool = True) -> None:
        with self._lock:
            stream = self._stream
            self._stream = None
            if clear_buffers:
                self._preroll.clear()
                self._clip_active = False
                self._clip_chunks.clear()
                self._test_active = False
                self._test_chunks.clear()
        if stream is not None:
            try:
                stream.stop()
            except Exception:
                pass
            try:
                stream.close()
            except Exception:
                pass

    def _on_audio_frames(self, indata: np.ndarray, _frames: int, _time_info: Any, _status: Any) -> None:
        try:
            pcm = np.asarray(indata, dtype=np.int16).tobytes()
        except Exception:
            return
        if not pcm:
            return

        now = time.monotonic()
        preroll_secs = max(0.0, float(self._config.get("preroll_seconds", 3.0)))
        cutoff = now - (preroll_secs + 0.5)

        with self._lock:
            if self._test_active:
                self._test_chunks.append(pcm)
            if self._clip_active:
                self._clip_chunks.append(pcm)
            else:
                self._preroll.append((now, pcm))
                while self._preroll and self._preroll[0][0] < cutoff:
                    self._preroll.popleft()

    def begin_clip(self, clip_start_ts: float) -> None:
        with self._lock:
            if self._stream is None:
                self._clip_active = False
                self._clip_chunks.clear()
                self._preroll.clear()
                return
            matched = [chunk for ts, chunk in self._preroll if ts >= (clip_start_ts - 0.15)]
            self._preroll.clear()
            self._clip_chunks = matched
            self._clip_active = True

    def discard_clip(self) -> None:
        with self._lock:
            self._clip_active = False
            self._clip_chunks.clear()

    def finish_clip(self, rollover: bool) -> tuple[bytes, int]:
        with self._lock:
            pcm = b"".join(self._clip_chunks)
            sr = self._sample_rate
            self._clip_chunks.clear()
            self._clip_active = bool(rollover and self._stream is not None)
            return pcm, sr

    def begin_test_clip(self) -> None:
        with self._lock:
            self._test_chunks.clear()
            self._test_active = self._stream is not None

    def finish_test_clip(self) -> tuple[bytes, int]:
        with self._lock:
            pcm = b"".join(self._test_chunks)
            sr = self._sample_rate
            self._test_chunks.clear()
            self._test_active = False
            return pcm, sr


class ClipRecorder:
    """Thread-safe RAM pre-roll buffer, state machine, and FFmpeg H.264 encoder."""

    def __init__(
        self,
        config: ConfigManager,
        notifier: WhatsAppNotifier,
        recordings_dir: Path = RECORDINGS_DIR,
        log_callback: Optional[Callable[[str], None]] = None,
    ) -> None:
        self._config = config
        self._notifier = notifier
        self._recordings_dir = Path(recordings_dir)
        self._recordings_dir.mkdir(parents=True, exist_ok=True)
        self._log_cb = log_callback

        self._lock = threading.RLock()
        self._preroll: deque[BufferedFrame] = deque(maxlen=45)
        self._last_push_ts: float = 0.0
        self._paused: bool = False
        self._monitoring_enabled: bool = True
        self._monitoring_epoch: int = 0

        # Active recording state
        self._state: str = "IDLE"  # "IDLE" | "TENTATIVE" | "CONFIRMED"
        self._clip_frames: list[BufferedFrame] = []
        self._clip_start_ts: float = 0.0
        self._clip_start_dt: datetime = datetime.now()
        self._last_trigger_ts: float = 0.0
        self._grace_start_ts: float = 0.0
        self._chunk_index: int = 1
        self._matched_names: set[str] = set()
        self._best_confidence: float = 0.0
        self._safe_seen_during_tentative: bool = False
        self._last_safe_seen_ts: float = 0.0
        self._safe_paused_active: bool = False

        # Latest raw frame reference for on-demand 3s test clip
        self._latest_frame_bgr: Optional[np.ndarray] = None
        self._test_clip_in_progress: bool = False

        # Background audio capture & encoding queue
        self._audio = AudioRingBuffer(config=config, log_callback=log_callback)
        self._encode_queue: queue.Queue[Optional[EncodeJob]] = queue.Queue()
        self._stop_event = threading.Event()
        self._encoder_thread: Optional[threading.Thread] = None

        self._ffmpeg_exe, self._ffmpeg_source = resolve_ffmpeg_exe()

    def _log(self, message: str) -> None:
        if self._log_cb:
            self._log_cb(message)

    @property
    def ffmpeg_info(self) -> tuple[Optional[str], str]:
        return self._ffmpeg_exe, self._ffmpeg_source

    def start(self) -> None:
        """Start the background H.264 FFmpeg encoder thread and optional audio stream."""
        self._audio.sync_with_config()
        if self._encoder_thread and self._encoder_thread.is_alive():
            return
        self._stop_event.clear()
        self._encoder_thread = threading.Thread(
            target=self._encoder_loop,
            name="Sentra-FFmpegEncoder",
            daemon=True,
        )
        self._encoder_thread.start()

    def sync_audio_stream(self) -> None:
        """Apply record_audio setting immediately without restarting the app."""
        self._audio.sync_with_config()

    def stop(self) -> None:
        """Stop audio stream and encoder thread cleanly without blocking indefinitely."""
        self._audio.stop_stream(clear_buffers=True)
        self._stop_event.set()
        self._encode_queue.put(None)
        if self._encoder_thread and self._encoder_thread.is_alive():
            self._encoder_thread.join(timeout=5.0)

    def set_paused(self, paused: bool) -> None:
        """Pause/resume recording (used during 1-Go FaceID enrollment)."""
        with self._lock:
            self._paused = paused
            if paused:
                self._scrap_active_locked(reason="Paused for FaceID enrollment")
                self._preroll.clear()
                self._audio.discard_clip()
                self._safe_paused_active = False
                self._last_safe_seen_ts = 0.0

    def set_monitoring_active(self, active: bool) -> None:
        """
        Stop or resume monitoring.

        When stopped (active=False), immediately deletes any active recording
        buffer, clears the pre-roll buffer, and cancels any pending encode jobs
        from the stopped session.
        """
        with self._lock:
            if active:
                if self._monitoring_enabled:
                    return
                self._monitoring_enabled = True
                self._last_push_ts = 0.0
                self._log("Monitoring STARTED — pre-roll buffer and surveillance active.")
                return

            self._monitoring_enabled = False
            self._monitoring_epoch += 1
            discarded_clip = len(self._clip_frames)
            discarded_preroll = len(self._preroll)
            had_active = self._state != "IDLE"

            self._state = "IDLE"
            self._clip_frames.clear()
            self._preroll.clear()
            self._audio.discard_clip()
            self._matched_names.clear()
            self._best_confidence = 0.0
            self._safe_seen_during_tentative = False
            self._last_safe_seen_ts = 0.0
            self._safe_paused_active = False
            self._chunk_index = 1

            # Drain pending non-test encode jobs from the stopped session
            kept: list[Optional[EncodeJob]] = []
            while True:
                try:
                    queued = self._encode_queue.get_nowait()
                except queue.Empty:
                    break
                if queued is None or queued.is_test:
                    kept.append(queued)
                self._encode_queue.task_done()
            for item in kept:
                self._encode_queue.put(item)

            if had_active:
                self._log(
                    f"Monitoring STOPPED — current recording deleted "
                    f"({discarded_clip} clip frame(s) discarded)."
                )
            else:
                self._log(
                    f"Monitoring STOPPED (pre-roll cleared: {discarded_preroll} frame(s))."
                )

    def _is_epoch_current(self, epoch: int) -> bool:
        with self._lock:
            return self._monitoring_enabled and epoch == self._monitoring_epoch

    def reset_on_mode_change(self, new_mode: str) -> None:
        """Cleanly scrap tentative clips or finalize confirmed clips when switching modes."""
        with self._lock:
            self._last_safe_seen_ts = 0.0
            self._safe_paused_active = False
            if self._state == "TENTATIVE":
                self._scrap_active_locked(reason=f"Mode switched to {new_mode}")
            elif self._state == "CONFIRMED":
                self._finalize_active_locked(now=time.monotonic(), rollover=False)

    def push_frame(self, frame_bgr: np.ndarray) -> None:
        """
        Ingest a live camera frame into the pre-roll deque or active clip buffer.

        Throttles ingestion to target_fps (~12-15 FPS) so buffered clips match
        WhatsApp playback rate and use minimal RAM.
        """
        if frame_bgr is None or frame_bgr.size == 0:
            return

        now = time.monotonic()
        snap = self._config.get_snapshot()
        target_fps = max(12.0, min(15.0, float(snap.get("target_fps", 14.0))))
        preroll_secs = max(0.0, float(snap.get("preroll_seconds", 3.0)))
        desired_maxlen = max(1, int(round(preroll_secs * target_fps)))

        with self._lock:
            self._latest_frame_bgr = frame_bgr
            if self._paused or not self._monitoring_enabled:
                return

            if self._preroll.maxlen != desired_maxlen:
                self._preroll = deque(self._preroll, maxlen=desired_maxlen)

            min_interval = 1.0 / target_fps
            if (now - self._last_push_ts) < min_interval:
                return
            self._last_push_ts = now

        jpeg_bytes = _encode_jpeg_bytes(frame_bgr)
        if jpeg_bytes is None:
            return

        resized_shape = _resize_for_storage(frame_bgr, max_width=640).shape
        bf = BufferedFrame(
            timestamp=now,
            jpeg_bytes=jpeg_bytes,
            width=int(resized_shape[1]),
            height=int(resized_shape[0]),
        )

        with self._lock:
            if self._paused or not self._monitoring_enabled:
                return
            if self._state in ("TENTATIVE", "CONFIRMED"):
                self._clip_frames.append(bf)
            else:
                self._preroll.append(bf)

    def update_state(
        self,
        mode: str,
        tracks: list[Any],
    ) -> None:
        """
        Advance the Watchlist / Sentry recording state machine from current tracks.
        """
        now = time.monotonic()
        snap = self._config.get_snapshot()
        hold_seconds = max(1.0, float(snap.get("hold_seconds", 10.0)))
        grace_seconds = max(0.2, float(snap.get("sentry_grace_seconds", 2.0)))
        max_clip_seconds = max(10.0, float(snap.get("max_clip_seconds", 60.0)))
        pause_when_safe = bool(snap.get("sentry_pause_when_safe_present", True))
        safe_grace_seconds = max(0.0, float(snap.get("sentry_safe_grace_seconds", 3.0)))

        with self._lock:
            if self._paused or not self._monitoring_enabled:
                return

            if mode == "watchlist":
                self._safe_paused_active = False
                self._last_safe_seen_ts = 0.0
                self._step_watchlist_locked(
                    now=now,
                    tracks=tracks,
                    hold_seconds=hold_seconds,
                    max_clip_seconds=max_clip_seconds,
                )
            else:
                self._step_sentry_locked(
                    now=now,
                    tracks=tracks,
                    hold_seconds=hold_seconds,
                    grace_seconds=grace_seconds,
                    max_clip_seconds=max_clip_seconds,
                    pause_when_safe=pause_when_safe,
                    safe_grace_seconds=safe_grace_seconds,
                )

    def _step_watchlist_locked(
        self,
        now: float,
        tracks: list[Any],
        hold_seconds: float,
        max_clip_seconds: float,
    ) -> None:
        target_tracks = [t for t in tracks if t.status == "TARGET"]

        if target_tracks:
            for t in target_tracks:
                if t.name:
                    self._matched_names.add(t.name)
                if t.score > self._best_confidence:
                    self._best_confidence = float(t.score)

            if self._state == "IDLE":
                self._start_clip_locked(state="CONFIRMED", now=now)
                names_str = ", ".join(sorted(self._matched_names)) or "Target"
                self._log(
                    f"[Watchlist] Recording STARTED (pre-roll={len(self._clip_frames)} frames) "
                    f"for target: {names_str}."
                )
            self._last_trigger_ts = now

        if self._state == "CONFIRMED":
            if (now - self._clip_start_ts) >= max_clip_seconds:
                self._log(
                    f"[Watchlist] {max_clip_seconds:.0f}s chunk limit reached — "
                    f"finalizing chunk {self._chunk_index} and rolling into chunk {self._chunk_index + 1}."
                )
                self._finalize_active_locked(now=now, rollover=True)
            elif not target_tracks and (now - self._last_trigger_ts) >= hold_seconds:
                self._log(
                    f"[Watchlist] {hold_seconds:.1f}s hold timer expired with 0 targets — finalizing clip."
                )
                self._finalize_active_locked(now=now, rollover=False)

    def _step_sentry_locked(
        self,
        now: float,
        tracks: list[Any],
        hold_seconds: float,
        grace_seconds: float,
        max_clip_seconds: float,
        pause_when_safe: bool,
        safe_grace_seconds: float,
    ) -> None:
        unknown_tracks = [t for t in tracks if t.status == "UNKNOWN"]
        safe_tracks = [t for t in tracks if t.status == "SAFE"]

        if pause_when_safe:
            if safe_tracks:
                self._last_safe_seen_ts = now
            in_safe_pause = bool(safe_tracks) or (
                self._last_safe_seen_ts > 0.0
                and (now - self._last_safe_seen_ts) < safe_grace_seconds
            )
            if in_safe_pause:
                if not self._safe_paused_active:
                    self._safe_paused_active = True
                    self._log("[Sentry] Recording PAUSED — confirmed SAFE person present.")
                if self._state == "TENTATIVE":
                    self._scrap_active_locked(reason="SAFE person present — Sentry paused")
                elif self._state == "CONFIRMED":
                    self._log(
                        "[Sentry] SAFE person arrived — finalizing pre-arrival intruder clip and pausing Sentry."
                    )
                    self._finalize_active_locked(now=now, rollover=False)
                return
            elif self._safe_paused_active:
                self._safe_paused_active = False
                self._log("[Sentry] Safe grace window expired — Sentry recording RESUMED.")
        elif self._safe_paused_active:
            self._safe_paused_active = False
            self._last_safe_seen_ts = 0.0
            self._log("[Sentry] Pause-when-SAFE disabled — Sentry recording RESUMED.")

        if safe_tracks and self._state == "TENTATIVE":
            self._safe_seen_during_tentative = True

        if unknown_tracks:
            if self._state == "IDLE":
                self._start_clip_locked(state="TENTATIVE", now=now)
                self._grace_start_ts = now
                self._safe_seen_during_tentative = False
                self._log(
                    f"[Sentry] TENTATIVE recording started (pre-roll={len(self._clip_frames)} frames) "
                    f"— awaiting {grace_seconds:.1f}s ArcFace grace verification."
                )

            self._last_trigger_ts = now

            if self._state == "TENTATIVE":
                # Check if any UNKNOWN track or tentative session exceeded the grace window
                oldest_unknown_age = max(
                    (now - float(getattr(t, "first_seen", now))) for t in unknown_tracks
                )
                if (now - self._grace_start_ts) >= grace_seconds or oldest_unknown_age >= grace_seconds:
                    self._state = "CONFIRMED"
                    self._log(
                        f"[Sentry] Clip PROMOTED to CONFIRMED intruder alert "
                        f"(unverified > {grace_seconds:.1f}s)."
                    )
        else:
            # Zero UNKNOWN tracks currently visible
            if self._state == "TENTATIVE":
                if self._safe_seen_during_tentative or safe_tracks:
                    self._scrap_active_locked(
                        reason="All tracks verified SAFE within grace window"
                    )
                    return

        # Handle chunking and hold expiration
        if self._state in ("TENTATIVE", "CONFIRMED"):
            if (now - self._clip_start_ts) >= max_clip_seconds:
                self._state = "CONFIRMED"
                self._log(
                    f"[Sentry] {max_clip_seconds:.0f}s chunk limit reached — "
                    f"finalizing chunk {self._chunk_index} and rolling into chunk {self._chunk_index + 1}."
                )
                self._finalize_active_locked(now=now, rollover=True)
            elif not unknown_tracks and (now - self._last_trigger_ts) >= hold_seconds:
                if self._state == "CONFIRMED":
                    self._log(
                        f"[Sentry] {hold_seconds:.1f}s hold timer expired with 0 UNKNOWN tracks — finalizing clip."
                    )
                    self._finalize_active_locked(now=now, rollover=False)
                else:
                    # Brief phantom detection that vanished before reaching grace window
                    self._scrap_active_locked(
                        reason="Transient unconfirmed detection vanished before grace threshold"
                    )

    def _start_clip_locked(self, state: str, now: float) -> None:
        self._state = state
        self._clip_frames = list(self._preroll)
        self._preroll.clear()
        self._clip_start_ts = self._clip_frames[0].timestamp if self._clip_frames else now
        self._clip_start_dt = datetime.now()
        self._last_trigger_ts = now
        self._grace_start_ts = now
        self._chunk_index = 1
        self._audio.begin_clip(self._clip_start_ts)

    def _scrap_active_locked(self, reason: str) -> None:
        self._audio.discard_clip()
        if self._state == "IDLE":
            return
        scrapped_count = len(self._clip_frames)
        self._state = "IDLE"
        self._clip_frames.clear()
        self._matched_names.clear()
        self._best_confidence = 0.0
        self._safe_seen_during_tentative = False
        self._chunk_index = 1
        self._log(f"Tentative clip SCRAPPED ({scrapped_count} frames discarded): {reason}.")

    def _finalize_active_locked(self, now: float, rollover: bool) -> None:
        frames = self._clip_frames
        mode = str(self._config.get("mode", "watchlist"))
        names = sorted(self._matched_names)
        best_conf = self._best_confidence
        started_at = self._clip_start_dt
        chunk_idx = self._chunk_index
        audio_pcm, audio_sr = self._audio.finish_clip(rollover=rollover)

        if frames:
            duration = max(1.0, now - self._clip_start_ts)
            job = EncodeJob(
                frames=list(frames),
                mode=mode,
                person_names=names,
                best_confidence=best_conf,
                duration_seconds=duration,
                started_at=started_at,
                chunk_index=chunk_idx,
                is_test=False,
                epoch=self._monitoring_epoch,
                audio_pcm=audio_pcm,
                audio_sample_rate=audio_sr,
            )
            self._encode_queue.put(job)
            self._log(
                f"Clip finalized (chunk {chunk_idx}, {len(frames)} frames, ~{duration:.1f}s) "
                "-> queued for H.264 encoding."
            )

        if rollover:
            self._clip_frames = []
            self._clip_start_ts = now
            self._clip_start_dt = datetime.now()
            self._chunk_index = chunk_idx + 1
            self._state = "CONFIRMED"
        else:
            self._state = "IDLE"
            self._clip_frames = []
            self._matched_names.clear()
            self._best_confidence = 0.0
            self._safe_seen_during_tentative = False
            self._chunk_index = 1

    def get_status(self) -> RecorderStatus:
        """Return current recorder telemetry for the GUI status badge."""
        now = time.monotonic()
        snap = self._config.get_snapshot()
        mode = str(snap.get("mode", "watchlist"))
        hold_seconds = float(snap.get("hold_seconds", 10.0))
        grace_seconds = float(snap.get("sentry_grace_seconds", 2.0))
        preroll_seconds = float(snap.get("preroll_seconds", 3.0))
        target_fps = float(snap.get("target_fps", 14.0))

        with self._lock:
            if not self._monitoring_enabled:
                return RecorderStatus(
                    state="STOPPED",
                    mode=mode,
                    hold_remaining=0.0,
                    grace_elapsed=0.0,
                    grace_target=grace_seconds,
                    clip_elapsed=0.0,
                    chunk_index=1,
                    preroll_frames=0,
                    active_frames=0,
                    badge_text="STOPPED",
                )

            if self._paused:
                return RecorderStatus(
                    state="PAUSED",
                    mode=mode,
                    hold_remaining=0.0,
                    grace_elapsed=0.0,
                    grace_target=grace_seconds,
                    clip_elapsed=0.0,
                    chunk_index=1,
                    preroll_frames=0,
                    active_frames=0,
                    badge_text="PAUSED (FaceID Scan)",
                )

            if mode == "sentry" and self._safe_paused_active:
                return RecorderStatus(
                    state="SAFE_PAUSED",
                    mode=mode,
                    hold_remaining=0.0,
                    grace_elapsed=0.0,
                    grace_target=grace_seconds,
                    clip_elapsed=0.0,
                    chunk_index=1,
                    preroll_frames=len(self._preroll),
                    active_frames=0,
                    badge_text="PAUSED | Safe Present",
                )

            if self._state == "IDLE":
                expected_preroll = max(1, int(round(preroll_seconds * target_fps)))
                buffered = len(self._preroll)
                badge = (
                    "IDLE"
                    if buffered >= expected_preroll
                    else f"BUFFERING... ({buffered}/{expected_preroll})"
                )
                return RecorderStatus(
                    state="IDLE",
                    mode=mode,
                    hold_remaining=0.0,
                    grace_elapsed=0.0,
                    grace_target=grace_seconds,
                    clip_elapsed=0.0,
                    chunk_index=1,
                    preroll_frames=buffered,
                    active_frames=0,
                    badge_text=badge,
                )

            hold_remaining = max(0.0, hold_seconds - (now - self._last_trigger_ts))
            grace_elapsed = max(0.0, now - self._grace_start_ts)
            clip_elapsed = max(0.0, now - self._clip_start_ts)

            if self._state == "TENTATIVE":
                badge = f"TENTATIVE | Grace: {grace_elapsed:.1f}/{grace_seconds:.1f}s"
            else:
                badge = (
                    f"REC [C{self._chunk_index}] | Hold: {hold_remaining:.1f}s"
                )

            return RecorderStatus(
                state=self._state,
                mode=mode,
                hold_remaining=hold_remaining,
                grace_elapsed=grace_elapsed,
                grace_target=grace_seconds,
                clip_elapsed=clip_elapsed,
                chunk_index=self._chunk_index,
                preroll_frames=len(self._preroll),
                active_frames=len(self._clip_frames),
                badge_text=badge,
            )

    def trigger_test_video_alert(self, duration_seconds: float = 3.0) -> tuple[bool, str]:
        """
        Capture a quick 3-second webcam clip in a background thread, encode via
        the same H.264 pipeline, and dispatch to all enabled WhatsApp recipients.
        """
        with self._lock:
            if self._test_clip_in_progress:
                return False, "A test video alert is already being recorded."
            if self._latest_frame_bgr is None:
                return False, "Webcam frame not available yet."
            self._test_clip_in_progress = True

        def _capture_test() -> None:
            record_audio = bool(self._config.get("record_audio", True))
            if record_audio:
                self._audio.sync_with_config()
                self._audio.begin_test_clip()
            try:
                snap = self._config.get_snapshot()
                fps = max(12.0, min(15.0, float(snap.get("target_fps", 14.0))))
                interval = 1.0 / fps
                total_frames = max(12, int(round(duration_seconds * fps)))
                captured: list[BufferedFrame] = []
                started_dt = datetime.now()
                start_mono = time.monotonic()

                self._log(f"Test Video Alert: Capturing {duration_seconds:.1f}s webcam clip...")
                for _ in range(total_frames):
                    if self._stop_event.is_set():
                        break
                    t0 = time.monotonic()
                    with self._lock:
                        frame = (
                            self._latest_frame_bgr.copy()
                            if self._latest_frame_bgr is not None
                            else None
                        )
                    if frame is not None:
                        jpg = _encode_jpeg_bytes(frame)
                        if jpg is not None:
                            shape = _resize_for_storage(frame, max_width=640).shape
                            captured.append(
                                BufferedFrame(
                                    timestamp=t0,
                                    jpeg_bytes=jpg,
                                    width=int(shape[1]),
                                    height=int(shape[0]),
                                )
                            )
                    sleep_time = interval - (time.monotonic() - t0)
                    if sleep_time > 0:
                        time.sleep(sleep_time)

                audio_pcm, audio_sr = (
                    self._audio.finish_test_clip() if record_audio else (b"", 44100)
                )

                if len(captured) < 2:
                    self._log("Test Video Alert failed: Not enough webcam frames captured.")
                    return

                elapsed = max(1.0, time.monotonic() - start_mono)
                self._encode_queue.put(
                    EncodeJob(
                        frames=captured,
                        mode=str(snap.get("mode", "watchlist")),
                        person_names=["Test Alert"],
                        best_confidence=1.0,
                        duration_seconds=elapsed,
                        started_at=started_dt,
                        chunk_index=1,
                        is_test=True,
                        audio_pcm=audio_pcm,
                        audio_sample_rate=audio_sr,
                    )
                )
            finally:
                if record_audio:
                    self._audio.finish_test_clip()
                with self._lock:
                    self._test_clip_in_progress = False

        threading.Thread(
            target=_capture_test,
            name="Sentra-TestAlertCapture",
            daemon=True,
        ).start()
        return True, "Recording 3-second test video clip..."

    def _encoder_loop(self) -> None:
        while not self._stop_event.is_set():
            try:
                job = self._encode_queue.get(timeout=0.5)
            except queue.Empty:
                continue

            if job is None:
                self._encode_queue.task_done()
                break

            try:
                self._process_encode_job(job)
            except Exception as exc:
                self._log(f"FFmpeg encoding error: {exc}")
            finally:
                self._encode_queue.task_done()

    def _process_encode_job(self, job: EncodeJob) -> None:
        if not job.is_test and not self._is_epoch_current(job.epoch):
            self._log("Discarded queued recording because monitoring was stopped.")
            return

        if len(job.frames) < 2:
            self._log("Encoding skipped: Clip had fewer than 2 frames.")
            return

        ffmpeg_exe, _ = resolve_ffmpeg_exe()
        if not ffmpeg_exe:
            self._log(
                "ERROR: FFmpeg unavailable (neither system PATH nor imageio-ffmpeg found). "
                "Cannot encode H.264 MP4."
            )
            return

        ts_label = job.started_at.strftime("%Y%m%d_%H%M%S")
        tag = "test" if job.is_test else job.mode
        out_path = self._recordings_dir / f"sentra_{tag}_{ts_label}_c{job.chunk_index}.mp4"
        temp_wav: Optional[Path] = None
        compressed_path = out_path.with_suffix(".crf34.mp4")

        snap = self._config.get_snapshot()
        out_fps = int(round(max(12.0, min(15.0, float(snap.get("target_fps", 14.0))))))
        has_audio = bool(job.audio_pcm)

        try:
            if has_audio:
                temp_wav = out_path.with_suffix(".tmp.wav")
                try:
                    with wave.open(str(temp_wav), "wb") as wf:
                        wf.setnchannels(1)
                        wf.setsampwidth(2)
                        wf.setframerate(max(8000, int(job.audio_sample_rate)))
                        wf.writeframes(job.audio_pcm)
                except Exception as exc:
                    self._log(f"Audio WAV temp write warning ({exc}) — encoding video-only.")
                    temp_wav.unlink(missing_ok=True)
                    temp_wav = None
                    has_audio = False

            ok = self._encode_frames_ffmpeg(
                ffmpeg_exe=ffmpeg_exe,
                frames=job.frames,
                out_path=out_path,
                out_fps=out_fps,
                crf=28,
                wav_path=temp_wav,
            )
            if not ok or not out_path.exists():
                self._log(f"FFmpeg failed to create {out_path.name}.")
                return

            if not job.is_test and not self._is_epoch_current(job.epoch):
                out_path.unlink(missing_ok=True)
                self._log(f"Deleted {out_path.name} because monitoring was stopped.")
                return

            size_bytes = out_path.stat().st_size
            size_mb = size_bytes / (1024 * 1024)
            audio_tag = "+AAC" if has_audio else "video-only"
            self._log(f"FFmpeg encoded {out_path.name} (CRF 28, {audio_tag}): {size_mb:.2f} MB.")

            # Enforce < 15.5 MB (Meta hard cap is 16 MB) with automatic CRF 34 fallback
            if size_bytes > META_MAX_VIDEO_BYTES:
                self._log(
                    f"{out_path.name} is {size_mb:.2f} MB (> 15.5 MB cap) — "
                    "re-encoding automatically at CRF 34..."
                )
                re_ok = self._reencode_crf34(
                    ffmpeg_exe, out_path, compressed_path, has_audio=has_audio
                )
                if re_ok and compressed_path.exists():
                    os.replace(compressed_path, out_path)
                    size_bytes = out_path.stat().st_size
                    size_mb = size_bytes / (1024 * 1024)
                    self._log(f"Re-encoded {out_path.name} (CRF 34, {audio_tag}): {size_mb:.2f} MB.")
                else:
                    self._log(f"Warning: CRF 34 re-encode failed for {out_path.name}.")
        finally:
            if temp_wav is not None and temp_wav.exists():
                temp_wav.unlink(missing_ok=True)
            if compressed_path.exists():
                compressed_path.unlink(missing_ok=True)

        # Build caption and dispatch to Meta Cloud API v25.0
        if job.is_test:
            caption = (
                f"SENTRA TEST ALERT: Camera & WhatsApp pipeline check at "
                f"{job.started_at.strftime('%Y-%m-%d %H:%M:%S')} "
                f"(duration: {job.duration_seconds:.1f}s)."
            )
            label = "Test Alert"
        else:
            primary_name = job.person_names[0] if len(job.person_names) == 1 else None
            names_display = (
                ", ".join(job.person_names)
                if job.person_names
                else "Unknown Intruder"
            )
            template = self._config.get_alert_template(primary_name)
            conf_str = (
                f"{job.best_confidence:.2f}" if job.best_confidence > 0 else "N/A"
            )
            caption = format_alert_caption(
                template=template,
                name=names_display,
                confidence=conf_str,
                mode=job.mode,
                duration=job.duration_seconds,
                timestamp=job.started_at,
            )
            if job.chunk_index > 1:
                caption += f" [Part {job.chunk_index}]"
            label = f"{job.mode.capitalize()} ({names_display})"

        self._notifier.enqueue_video(out_path, caption, label=label)

    def _encode_frames_ffmpeg(
        self,
        ffmpeg_exe: str,
        frames: list[BufferedFrame],
        out_path: Path,
        out_fps: int,
        crf: int,
        wav_path: Optional[Path] = None,
    ) -> bool:
        first = frames[0]
        w, h = first.width, first.height
        span = max(0.3, frames[-1].timestamp - frames[0].timestamp)
        in_fps = max(2.0, min(30.0, (len(frames) - 1) / span))

        cmd = [
            ffmpeg_exe,
            "-y",
            "-loglevel",
            "error",
            "-f",
            "rawvideo",
            "-vcodec",
            "rawvideo",
            "-pix_fmt",
            "bgr24",
            "-s",
            f"{w}x{h}",
            "-r",
            f"{in_fps:.3f}",
            "-i",
            "-",
        ]
        if wav_path is not None:
            cmd.extend(["-i", str(wav_path)])

        cmd.extend(
            [
                "-vf",
                f"scale='min(640,iw)':-2,fps={out_fps}",
                "-c:v",
                "libx264",
                "-preset",
                "veryfast",
                "-crf",
                str(crf),
                "-pix_fmt",
                "yuv420p",
            ]
        )
        if wav_path is not None:
            cmd.extend(
                [
                    "-c:a",
                    "aac",
                    "-b:a",
                    "64k",
                    "-ac",
                    "1",
                    "-ar",
                    "44100",
                    "-shortest",
                ]
            )
        else:
            cmd.append("-an")

        cmd.extend(["-movflags", "+faststart", str(out_path)])

        creation_flags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
        proc = subprocess.Popen(
            cmd,
            stdin=subprocess.PIPE,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
            creationflags=creation_flags,
        )

        assert proc.stdin is not None
        try:
            for bf in frames:
                img = _decode_jpeg_bytes(bf.jpeg_bytes)
                if img is None:
                    continue
                if img.shape[1] != w or img.shape[0] != h:
                    img = cv2.resize(img, (w, h), interpolation=cv2.INTER_AREA)
                proc.stdin.write(img.tobytes())
            proc.stdin.close()
        except BrokenPipeError:
            pass
        except Exception as exc:
            self._log(f"FFmpeg pipe error: {exc}")

        _, stderr_data = proc.communicate(timeout=120)
        if proc.returncode != 0:
            err_text = stderr_data.decode("utf-8", errors="replace").strip()
            if err_text:
                self._log(f"FFmpeg stderr: {err_text[:250]}")
            return False
        return True

    def _reencode_crf34(
        self,
        ffmpeg_exe: str,
        src_path: Path,
        dst_path: Path,
        has_audio: bool = False,
    ) -> bool:
        cmd = [
            ffmpeg_exe,
            "-y",
            "-loglevel",
            "error",
            "-i",
            str(src_path),
            "-c:v",
            "libx264",
            "-preset",
            "veryfast",
            "-crf",
            "34",
            "-pix_fmt",
            "yuv420p",
            "-c:a" if has_audio else "-an",
        ]
        if has_audio:
            cmd.append("copy")
        cmd.extend(["-movflags", "+faststart", str(dst_path)])
        creation_flags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
        res = subprocess.run(
            cmd,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
            creationflags=creation_flags,
            timeout=120,
        )
        if res.returncode != 0:
            err_text = res.stderr.decode("utf-8", errors="replace").strip()
            if err_text:
                self._log(f"FFmpeg CRF 34 stderr: {err_text[:250]}")
            return False
        return True
