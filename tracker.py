"""
tracker.py — Two-stage CPU neural tracking pipeline + 1-Go 3-angle FaceID enrollment.

Stage 1 (every inference tick):
    YOLO11n (yolo11n.pt) + ByteTrack on classes=[0] (person) at imgsz=320.
Stage 2 (ArcFace ONLY on UNKNOWN tracks, throttled ~0.35s per track):
    Crop upper ~50% of person bbox (+ small padding) -> InsightFace buffalo_l ArcFace.
    Tag track as TARGET (Watchlist) or SAFE (Sentry) and stop running ArcFace on
    that track_id until ByteTrack loses the body or ID-Swap Protection resets it.
ID-Swap Protection:
    If any SAFE or TARGET person box overlaps another person box with IoU > 0.35,
    reset status back to UNKNOWN for immediate re-verification.
"""

from __future__ import annotations

import threading
import time
from dataclasses import dataclass
from typing import Any, Callable, Optional

import cv2
import numpy as np

from config import (
    ARCFACE_THROTTLE_SECONDS,
    ENROLL_DEBOUNCE_SECONDS,
    ID_SWAP_IOU_THRESHOLD,
    YOLO_IMGSZ,
    YOLO_MODEL_NAME,
    ConfigManager,
)
from database import FaceDatabase

# BGR colors for bounding box states
COLOR_UNKNOWN = (0, 215, 255)   # Yellow
COLOR_SAFE = (70, 220, 80)      # Green
COLOR_TARGET = (60, 60, 255)    # Red
COLOR_HUD_ACCENT = (255, 190, 40)


def compute_iou(box_a: tuple[int, int, int, int], box_b: tuple[int, int, int, int]) -> float:
    """Compute Intersection-over-Union between two (x1, y1, x2, y2) bounding boxes."""
    ax1, ay1, ax2, ay2 = box_a
    bx1, by1, bx2, by2 = box_b

    ix1 = max(ax1, bx1)
    iy1 = max(ay1, by1)
    ix2 = min(ax2, bx2)
    iy2 = min(ay2, by2)

    iw = max(0, ix2 - ix1)
    ih = max(0, iy2 - iy1)
    inter = iw * ih
    if inter <= 0:
        return 0.0

    area_a = max(0, ax2 - ax1) * max(0, ay2 - ay1)
    area_b = max(0, bx2 - bx1) * max(0, by2 - by1)
    union = area_a + area_b - inter
    if union <= 0:
        return 0.0
    return float(inter / union)


def estimate_face_yaw(face: Any) -> tuple[float, str]:
    """
    Estimate head yaw angle in degrees from InsightFace face attributes.

    Uses 3D head pose yaw (face.pose[1]) when available, falling back to
    2D 5-point eye/nose landmark ratio.
    """
    pose = getattr(face, "pose", None)
    if pose is not None and len(pose) >= 3:
        try:
            yaw = float(pose[1])
            if np.isfinite(yaw):
                return yaw, "3D Pose"
        except Exception:
            pass

    kps = getattr(face, "kps", None)
    if kps is not None and len(kps) >= 3:
        left_eye_x = float(kps[0][0])
        right_eye_x = float(kps[1][0])
        nose_x = float(kps[2][0])
        eye_mid_x = (left_eye_x + right_eye_x) / 2.0
        eye_dist = max(1.0, abs(right_eye_x - left_eye_x))
        ratio = (nose_x - eye_mid_x) / eye_dist
        return float(ratio * 50.0), "2D Ratio"

    return 0.0, "Fallback"


@dataclass
class TrackState:
    track_id: int
    status: str = "UNKNOWN"  # "UNKNOWN" | "SAFE" | "TARGET"
    name: Optional[str] = None
    score: float = 0.0
    last_face_check: float = 0.0
    first_seen: float = 0.0
    last_seen: float = 0.0
    bbox: tuple[int, int, int, int] = (0, 0, 0, 0)
    arcface_cached: bool = False


class FaceEnrollmentSession:
    """
    1-Go 3-Angle FaceID enrollment controller.

    Captures front (|yaw| <= 8.5 deg), left (yaw < -13 deg), and right (yaw > 13 deg)
    in a single sweep with ~0.55s debounce while displaying a live HUD overlay.
    """

    def __init__(
        self,
        person_name: str,
        custom_message: Optional[str],
        database: FaceDatabase,
        on_complete: Callable[[bool, str], None],
    ) -> None:
        self.person_name = person_name
        self.custom_message = custom_message
        self._database = database
        self._on_complete = on_complete

        self.captured: dict[str, np.ndarray] = {}
        self.last_capture_ts: float = 0.0
        self.cancelled: bool = False
        self.finished: bool = False

    def cancel(self) -> None:
        self.cancelled = True
        self.finished = True

    def process_frame(self, frame_bgr: np.ndarray) -> np.ndarray:
        """Analyze full frame for face pose, auto-capture 3 angles, and return HUD overlay."""
        display = frame_bgr.copy()
        h, w = display.shape[:2]

        if self.cancelled or self.finished:
            return display

        faces = self._database.detect_faces(frame_bgr)
        now = time.monotonic()

        yaw_text = "No face detected"
        if faces:
            face = max(
                faces,
                key=lambda f: float(max(0.0, f.bbox[2] - f.bbox[0]) * max(0.0, f.bbox[3] - f.bbox[1])),
            )
            x1, y1, x2, y2 = [int(v) for v in face.bbox[:4]]
            cv2.rectangle(display, (x1, y1), (x2, y2), COLOR_HUD_ACCENT, 2)

            yaw, yaw_src = estimate_face_yaw(face)
            yaw_text = f"Yaw: {yaw:+.1f} deg ({yaw_src})"

            debounced = (now - self.last_capture_ts) >= ENROLL_DEBOUNCE_SECONDS
            if debounced:
                target_angle: Optional[str] = None
                if "front" not in self.captured and abs(yaw) <= 8.5:
                    target_angle = "front"
                elif "left" not in self.captured and yaw < -13.0:
                    target_angle = "left"
                elif "right" not in self.captured and yaw > 13.0:
                    target_angle = "right"

                if target_angle is not None:
                    # Save raw clean frame without HUD text
                    self.captured[target_angle] = frame_bgr.copy()
                    self.last_capture_ts = now

        # Draw translucent dark HUD header & angle checklist
        overlay = display.copy()
        cv2.rectangle(overlay, (0, 0), (w, 86), (18, 22, 30), -1)
        cv2.addWeighted(overlay, 0.78, display, 0.22, 0, display)

        cv2.putText(
            display,
            f"1-GO FACEID ENROLLMENT: {self.person_name}",
            (14, 26),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            (240, 245, 255),
            2,
            cv2.LINE_AA,
        )
        cv2.putText(
            display,
            yaw_text,
            (14, 52),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (180, 220, 255),
            1,
            cv2.LINE_AA,
        )

        # Checklist badges
        angles = [
            ("front", "FRONT (<=8.5d)"),
            ("left", "LEFT (<-13d)"),
            ("right", "RIGHT (>13d)"),
        ]
        bx = 14
        for key, label in angles:
            done = key in self.captured
            color = (70, 220, 90) if done else (110, 125, 145)
            prefix = "[OK]" if done else "[  ]"
            text = f"{prefix} {label}"
            cv2.putText(
                display,
                text,
                (bx, 76),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.48,
                color,
                2 if done else 1,
                cv2.LINE_AA,
            )
            bx += 175

        if len(self.captured) == 3 and not self.finished:
            self.finished = True
            ok, msg = self._database.save_enrolled_angles(
                self.person_name,
                self.captured,
                self.custom_message,
            )
            self._on_complete(ok, msg)

        return display


class TwoStageTracker:
    """
    Two-stage CPU surveillance tracker:
      Stage 1: YOLO11n + ByteTrack (classes=[0], imgsz=320)
      Stage 2: InsightFace ArcFace on UNKNOWN tracks only + ID-Swap protection
    """

    def __init__(
        self,
        config: ConfigManager,
        database: FaceDatabase,
        log_callback: Optional[Callable[[str], None]] = None,
    ) -> None:
        self._config = config
        self._database = database
        self._log_cb = log_callback

        self._lock = threading.Lock()
        self._yolo: Any = None
        self._yolo_error: Optional[str] = None
        self._tracks: dict[int, TrackState] = {}
        self._enrollment: Optional[FaceEnrollmentSession] = None

    def _log(self, message: str) -> None:
        if self._log_cb:
            self._log_cb(message)

    def initialize_models(self) -> bool:
        """Load YOLO11n on CPU and initialize InsightFace buffalo_l."""
        if self._yolo is None:
            try:
                from ultralytics import YOLO  # type: ignore

                self._yolo = YOLO(YOLO_MODEL_NAME)
                self._yolo_error = None
                self._log(
                    f"YOLO11n ('{YOLO_MODEL_NAME}') loaded on CPU "
                    f"(classes=[0], ByteTrack, imgsz={YOLO_IMGSZ})."
                )
            except Exception as exc:
                self._yolo_error = str(exc)
                self._log(f"ERROR: Failed to load {YOLO_MODEL_NAME}: {exc}")
                return False

        self._database.initialize_model()
        return True

    def reset_tracks(self) -> None:
        """Clear active track state (e.g., when switching modes or finishing enrollment)."""
        with self._lock:
            self._tracks.clear()

    def start_enrollment(
        self,
        person_name: str,
        custom_message: Optional[str],
        on_complete: Callable[[bool, str], None],
    ) -> None:
        """Enter 1-Go 3-Angle FaceID enrollment mode (pauses normal tracking)."""
        with self._lock:
            self._tracks.clear()
            self._enrollment = FaceEnrollmentSession(
                person_name=person_name,
                custom_message=custom_message,
                database=self._database,
                on_complete=on_complete,
            )

    def cancel_enrollment(self) -> None:
        with self._lock:
            if self._enrollment is not None:
                self._enrollment.cancel()
                self._enrollment = None

    def clear_enrollment(self) -> None:
        with self._lock:
            self._enrollment = None

    @property
    def is_enrolling(self) -> bool:
        with self._lock:
            return self._enrollment is not None and not self._enrollment.finished

    def process_frame(self, frame_bgr: np.ndarray) -> tuple[np.ndarray, list[TrackState]]:
        """
        Process one live webcam frame.

        Returns (annotated_frame_bgr, active_track_states).
        """
        with self._lock:
            enroll = self._enrollment

        if enroll is not None:
            if not enroll.finished:
                hud_frame = enroll.process_frame(frame_bgr)
                if enroll.finished:
                    self.clear_enrollment()
                return hud_frame, []
            else:
                self.clear_enrollment()

        if self._yolo is None:
            if not self.initialize_models():
                annotated = frame_bgr.copy()
                cv2.putText(
                    annotated,
                    f"Model Init Error: {self._yolo_error or 'Check dependencies'}",
                    (16, 36),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.65,
                    (60, 60, 255),
                    2,
                )
                return annotated, []

        snap = self._config.get_snapshot()
        mode = str(snap.get("mode", "watchlist"))
        threshold = float(snap.get("similarity_threshold", 0.50))
        sentry_grace = float(snap.get("sentry_grace_seconds", 2.0))
        now = time.monotonic()

        # --- Stage 1: YOLO11n + ByteTrack (person only) ---
        results = self._yolo.track(
            frame_bgr,
            persist=True,
            tracker="bytetrack.yaml",
            classes=[0],
            imgsz=YOLO_IMGSZ,
            verbose=False,
        )

        fh, fw = frame_bgr.shape[:2]
        active_ids: list[int] = []
        active_tracks: list[TrackState] = []

        with self._lock:
            if results and len(results) > 0 and results[0].boxes is not None:
                boxes = results[0].boxes
                xyxy_list = boxes.xyxy.cpu().numpy() if boxes.xyxy is not None else []
                ids_list = (
                    boxes.id.int().cpu().tolist()
                    if boxes.id is not None
                    else [None] * len(xyxy_list)
                )

                for coords, raw_id in zip(xyxy_list, ids_list):
                    if raw_id is None:
                        continue
                    tid = int(raw_id)
                    x1 = max(0, min(fw - 1, int(coords[0])))
                    y1 = max(0, min(fh - 1, int(coords[1])))
                    x2 = max(x1 + 1, min(fw, int(coords[2])))
                    y2 = max(y1 + 1, min(fh, int(coords[3])))

                    track = self._tracks.get(tid)
                    if track is None:
                        track = TrackState(
                            track_id=tid,
                            status="UNKNOWN",
                            first_seen=now,
                            last_seen=now,
                            bbox=(x1, y1, x2, y2),
                        )
                        self._tracks[tid] = track
                    else:
                        track.last_seen = now
                        track.bbox = (x1, y1, x2, y2)

                    active_ids.append(tid)
                    active_tracks.append(track)

            # Prune tracks lost by ByteTrack
            stale_ids = [
                tid
                for tid, tr in self._tracks.items()
                if tid not in active_ids and (now - tr.last_seen) > 1.5
            ]
            for tid in stale_ids:
                self._tracks.pop(tid, None)

            # --- ID-Swap Protection (IoU > 0.35 resets SAFE/TARGET -> UNKNOWN) ---
            if len(active_tracks) > 1:
                to_reset: list[TrackState] = []
                for i, tr_a in enumerate(active_tracks):
                    if tr_a.status not in ("SAFE", "TARGET"):
                        continue
                    for j, tr_b in enumerate(active_tracks):
                        if i == j:
                            continue
                        if compute_iou(tr_a.bbox, tr_b.bbox) > ID_SWAP_IOU_THRESHOLD:
                            to_reset.append(tr_a)
                            break

                for tr in to_reset:
                    prev_status = tr.status
                    prev_name = tr.name or "Unknown"
                    tr.status = "UNKNOWN"
                    tr.name = None
                    tr.score = 0.0
                    tr.arcface_cached = False
                    tr.last_face_check = 0.0
                    self._log(
                        f"ID-Swap Protection: Track #{tr.track_id} ({prev_status}: {prev_name}) "
                        f"overlapped another person (IoU > {ID_SWAP_IOU_THRESHOLD:.2f}) -> reset to UNKNOWN."
                    )

        # --- Stage 2: ArcFace ONLY on UNKNOWN tracks (throttled ~0.35s) ---
        for tr in active_tracks:
            if tr.status != "UNKNOWN":
                continue
            if (now - tr.last_face_check) < ARCFACE_THROTTLE_SECONDS:
                continue

            tr.last_face_check = now
            x1, y1, x2, y2 = tr.bbox
            bw = x2 - x1
            bh = y2 - y1
            if bw < 20 or bh < 20:
                continue

            # Crop upper ~50% of person bbox with small padding
            cx1 = max(0, int(x1 - 0.08 * bw))
            cx2 = min(fw, int(x2 + 0.08 * bw))
            cy1 = max(0, int(y1 - 0.08 * bh))
            cy2 = min(fh, int(y1 + 0.55 * bh))
            crop = frame_bgr[cy1:cy2, cx1:cx2]
            if crop.size == 0:
                continue

            face = self._database.extract_largest_face(crop)
            if face is None or getattr(face, "embedding", None) is None:
                continue

            matched_name, sim_score = self._database.match_embedding(face.embedding, threshold)
            if matched_name is not None:
                if mode == "watchlist":
                    tr.status = "TARGET"
                else:
                    tr.status = "SAFE"
                tr.name = matched_name
                tr.score = sim_score
                tr.arcface_cached = True
                self._log(
                    f"Track #{tr.track_id} matched '{matched_name}' "
                    f"(score={sim_score:.2f} >= {threshold:.2f}) -> {tr.status} (ArcFace cached)."
                )

        # Render annotated frame for Live Monitor
        annotated = self._draw_tracks(frame_bgr, active_tracks, mode, sentry_grace, now)
        # Return shallow snapshots for thread-safe downstream consumption
        snapshots = [
            TrackState(
                track_id=t.track_id,
                status=t.status,
                name=t.name,
                score=t.score,
                last_face_check=t.last_face_check,
                first_seen=t.first_seen,
                last_seen=t.last_seen,
                bbox=t.bbox,
                arcface_cached=t.arcface_cached,
            )
            for t in active_tracks
        ]
        return annotated, snapshots

    def _draw_tracks(
        self,
        frame_bgr: np.ndarray,
        tracks: list[TrackState],
        mode: str,
        sentry_grace: float,
        now: float,
    ) -> np.ndarray:
        out = frame_bgr.copy()
        for tr in tracks:
            x1, y1, x2, y2 = tr.bbox
            if tr.status == "SAFE":
                color = COLOR_SAFE
                label = f"ID #{tr.track_id} | SAFE: {tr.name} ({tr.score:.2f})"
                if tr.arcface_cached:
                    label += " (ArcFace cached)"
            elif tr.status == "TARGET":
                color = COLOR_TARGET
                label = f"ID #{tr.track_id} | TARGET: {tr.name} ({tr.score:.2f})"
                if tr.arcface_cached:
                    label += " (ArcFace cached)"
            else:
                if mode == "sentry" and (now - tr.first_seen) >= sentry_grace:
                    color = COLOR_TARGET
                    label = f"ID #{tr.track_id} | INTRUDER (UNVERIFIED)"
                else:
                    color = COLOR_UNKNOWN
                    label = f"ID #{tr.track_id} | UNKNOWN"

            cv2.rectangle(out, (x1, y1), (x2, y2), color, 2)

            (tw, th), baseline = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.50, 1)
            label_y1 = max(0, y1 - th - baseline - 8)
            label_y2 = max(th + baseline + 8, y1)
            cv2.rectangle(out, (x1, label_y1), (min(out.shape[1], x1 + tw + 10), label_y2), color, -1)
            text_color = (15, 15, 15) if color == COLOR_UNKNOWN else (255, 255, 255)
            cv2.putText(
                out,
                label,
                (x1 + 5, label_y2 - baseline - 3),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.50,
                text_color,
                1,
                cv2.LINE_AA,
            )
        return out
