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

import math
import threading
import time
from dataclasses import dataclass
from typing import Any, Callable, Optional

import cv2
import numpy as np

from config import (
    ARCFACE_THROTTLE_SECONDS,
    ENROLL_BURST_SECONDS,
    ENROLL_MAX_CENTER_SHIFT_PX,
    ENROLL_MAX_LUMA,
    ENROLL_MIN_DET_SCORE,
    ENROLL_MIN_FACE_PX,
    ENROLL_MIN_LUMA,
    ENROLL_MIN_SHARPNESS,
    ID_SWAP_IOU_THRESHOLD,
    INSIGHTFACE_ALLOWED_MODULES,
    INSIGHTFACE_DET_SIZE,
    INSIGHTFACE_MODEL_NAME,
    MIN_PERSON_BOX_AREA_RATIO,
    MIN_PERSON_TRACK_FRAMES,
    SENTRY_PERSON_CONF,
    WATCHLIST_PERSON_CONF,
    YOLO_IMGSZ,
    YOLO_IMGSZ_OPTIONS,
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


ANGLE_ORDER = ("front", "left", "right")
ANGLE_DISPLAY_LABELS = {
    "front": ("1/3 Front", "Look straight ahead (|yaw| <= 8.5d)"),
    "left": ("2/3 Left", "Turn head LEFT (yaw < -13d)"),
    "right": ("3/3 Right", "Turn head RIGHT (yaw > 13d)"),
}


@dataclass
class FaceQualityResult:
    passed: bool
    reason: str
    bbox: tuple[int, int, int, int]
    center: tuple[float, float]
    det_score: float
    mean_luma: float
    sharpness: float


@dataclass
class CapturedAngle:
    angle: str
    frame_bgr: np.ndarray
    sharpness: float
    yaw: float
    det_score: float
    mean_luma: float


def ensure_trimmed_face_app(
    database: FaceDatabase,
    log_cb: Optional[Callable[[str], None]] = None,
) -> bool:
    """
    Ensure InsightFace buffalo_l is initialized with only the required modules
    (detection, recognition, landmark_3d_68), omitting genderage and 2D landmarks.
    """
    with database._analyzer_lock:  # type: ignore[attr-defined]
        app = database._face_app  # type: ignore[attr-defined]
        if app is None:
            try:
                from insightface.app import FaceAnalysis  # type: ignore

                app = FaceAnalysis(
                    name=INSIGHTFACE_MODEL_NAME,
                    providers=["CPUExecutionProvider"],
                    allowed_modules=list(INSIGHTFACE_ALLOWED_MODULES),
                )
                app.prepare(ctx_id=-1, det_size=INSIGHTFACE_DET_SIZE)
                database._face_app = app  # type: ignore[attr-defined]
                database._model_error = None  # type: ignore[attr-defined]
                if log_cb:
                    log_cb(
                        f"InsightFace '{INSIGHTFACE_MODEL_NAME}' initialized with trimmed modules "
                        f"{list(INSIGHTFACE_ALLOWED_MODULES)} (det_size={INSIGHTFACE_DET_SIZE})."
                    )
                return True
            except Exception as exc:
                database._model_error = str(exc)  # type: ignore[attr-defined]
                if log_cb:
                    log_cb(f"ERROR: Failed to initialize trimmed InsightFace: {exc}")
                return False

        # If database.start_auto_sync() loaded all sub-models first, prune unused ones
        models = getattr(app, "models", None)
        if isinstance(models, dict):
            removed = [k for k in ("genderage", "landmark_2d_106") if k in models]
            for k in removed:
                models.pop(k, None)
            if removed and log_cb:
                log_cb(f"Trimmed unused InsightFace sub-models: {', '.join(removed)}.")
        return True


def _detect_faces_lightweight(database: FaceDatabase, image_bgr: np.ndarray) -> list[Any]:
    """
    Run detection + optional 3D landmark alignment ONLY (skipping ArcFace recognition)
    during live enrollment preview frames to eliminate CPU lag.
    """
    if not ensure_trimmed_face_app(database):
        return []
    if image_bgr is None or image_bgr.size == 0:
        return []

    with database._analyzer_lock:  # type: ignore[attr-defined]
        app = database._face_app  # type: ignore[attr-defined]
        if app is None:
            return []

        det_model = getattr(app, "det_model", None)
        if det_model is None:
            try:
                return list(app.get(image_bgr))
            except Exception:
                return []

        try:
            bboxes, kpss = det_model.detect(image_bgr, max_num=0, metric="default")
        except Exception:
            return []

        if bboxes is None or len(bboxes) == 0:
            return []

        try:
            from insightface.app.common import Face  # type: ignore
        except Exception:
            Face = dict  # type: ignore

        faces: list[Any] = []
        for i in range(bboxes.shape[0]):
            bbox = bboxes[i, 0:4]
            det_score = float(bboxes[i, 4])
            kps = kpss[i] if kpss is not None else None
            face = Face(bbox=bbox, kps=kps, det_score=det_score)
            faces.append(face)

        # Populate 3D pose only when exactly 1 face is in frame (still skips recognition)
        if len(faces) == 1:
            models = getattr(app, "models", None)
            if isinstance(models, dict) and "landmark_3d_68" in models:
                try:
                    models["landmark_3d_68"].get(image_bgr, faces[0])
                except Exception:
                    pass

        return faces


def assess_face_quality(
    frame_bgr: np.ndarray,
    face: Any,
    min_face_px: int,
    min_det_score: float,
    min_luma: float,
    max_luma: float,
    min_sharpness: float,
) -> FaceQualityResult:
    """
    Evaluate Face Image Quality Assessment (FIQA) on the face crop:
      - Minimum bounding-box width/height
      - Minimum detector confidence
      - Mean grayscale luminance within [min_luma, max_luma]
      - Laplacian variance sharpness on a 160x160 normalized grayscale crop
        (trimmed at most 2% per edge, no pre-blur so fine facial edges remain)
    """
    fh, fw = frame_bgr.shape[:2]
    raw_box = getattr(face, "bbox", (0, 0, 0, 0))
    x1 = max(0, min(fw - 1, int(raw_box[0])))
    y1 = max(0, min(fh - 1, int(raw_box[1])))
    x2 = max(x1 + 1, min(fw, int(raw_box[2])))
    y2 = max(y1 + 1, min(fh, int(raw_box[3])))

    bw = x2 - x1
    bh = y2 - y1
    center = ((x1 + x2) / 2.0, (y1 + y2) / 2.0)
    det_score = float(getattr(face, "det_score", 0.0) or 0.0)

    crop = frame_bgr[y1:y2, x1:x2]
    if crop.size == 0:
        return FaceQualityResult(
            passed=False,
            reason="No face detected",
            bbox=(x1, y1, x2, y2),
            center=center,
            det_score=det_score,
            mean_luma=0.0,
            sharpness=0.0,
        )

    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    mean_luma = float(np.mean(gray))

    ch, cw = gray.shape[:2]
    trim_x = int(cw * 0.02)
    trim_y = int(ch * 0.02)
    if cw > trim_x * 2 + 4 and ch > trim_y * 2 + 4:
        inner_gray = gray[trim_y : ch - trim_y, trim_x : cw - trim_x]
    else:
        inner_gray = gray

    interp = cv2.INTER_AREA if (inner_gray.shape[1] > 160 or inner_gray.shape[0] > 160) else cv2.INTER_LINEAR
    norm_gray = cv2.resize(inner_gray, (160, 160), interpolation=interp)
    sharpness = float(cv2.Laplacian(norm_gray, cv2.CV_64F).var())

    if bw < min_face_px or bh < min_face_px:
        reason = "Move closer"
        passed = False
    elif det_score < min_det_score:
        reason = "Face unclear"
        passed = False
    elif mean_luma < min_luma:
        reason = "Fix lighting (too dark)"
        passed = False
    elif mean_luma > max_luma:
        reason = "Fix lighting (too bright)"
        passed = False
    elif min_sharpness > 0.0 and sharpness < min_sharpness:
        reason = "Hold still (blurry)"
        passed = False
    else:
        reason = "OK"
        passed = True

    return FaceQualityResult(
        passed=passed,
        reason=reason,
        bbox=(x1, y1, x2, y2),
        center=center,
        det_score=det_score,
        mean_luma=mean_luma,
        sharpness=sharpness,
    )


def _check_target_angle(angle: str, yaw: float) -> tuple[bool, str]:
    if angle == "front":
        return (abs(yaw) <= 8.5), "Look straight ahead"
    if angle == "left":
        return (yaw < -13.0), "Turn head LEFT"
    if angle == "right":
        return (yaw > 13.0), "Turn head RIGHT"
    return False, "Align face"


@dataclass
class TrackState:
    track_id: int
    status: str = "UNKNOWN"  # "UNKNOWN" | "SAFE" | "TARGET"
    name: Optional[str] = None
    score: float = 0.0
    person_conf: float = 0.0
    last_face_check: float = 0.0
    first_seen: float = 0.0
    last_seen: float = 0.0
    bbox: tuple[int, int, int, int] = (0, 0, 0, 0)
    arcface_cached: bool = False
    consecutive_hits: int = 0
    missed_frames: int = 0
    confirmed: bool = False


class FaceEnrollmentSession:
    """
    Hold-Steady + Best-Shot Burst 1-Go 3-Angle FaceID enrollment controller.

    Sequentially captures Front (|yaw| <= 8.5 deg), Left (yaw < -13 deg), and
    Right (yaw > 13 deg). Live preview frames run face detection + landmarks only
    (no ArcFace embeddings). Each angle requires FIQA quality checks, steady face
    center, and a ~1.2s burst window selecting only the sharpest frame, followed
    by ArcFace embedding verification before opening the pre-save Review Dialog.
    """

    def __init__(
        self,
        person_name: str,
        custom_message: Optional[str],
        config: ConfigManager,
        database: FaceDatabase,
        on_ready_for_review: Callable[[dict[str, CapturedAngle]], None],
        log_callback: Optional[Callable[[str], None]] = None,
    ) -> None:
        self.person_name = person_name
        self.custom_message = custom_message
        self._config = config
        self._database = database
        self._on_ready_for_review = on_ready_for_review
        self._log_cb = log_callback

        self.captured: dict[str, CapturedAngle] = {}
        self.cancelled: bool = False
        self.finished: bool = False
        self.review_pending: bool = False

        # Steadiness & best-shot burst state
        self._prev_center: Optional[tuple[float, float]] = None
        self._burst_angle: Optional[str] = None
        self._burst_start_ts: float = 0.0
        self._burst_last_valid_ts: float = 0.0
        self._burst_best: Optional[CapturedAngle] = None
        self._last_latency_ms: float = 0.0
        self._force_snap_requested: bool = False

    def request_manual_snap(self) -> None:
        """Request immediate capture of the current target angle on the next frame."""
        self._force_snap_requested = True

    def _log(self, msg: str) -> None:
        if self._log_cb:
            self._log_cb(msg)

    def _reset_burst(self) -> None:
        self._burst_angle = None
        self._burst_start_ts = 0.0
        self._burst_last_valid_ts = 0.0
        self._burst_best = None

    def cancel(self) -> None:
        self.cancelled = True
        self.finished = True
        self.review_pending = False
        self._reset_burst()

    def retake_angle(self, angle: str) -> None:
        """Discard a single locked angle and re-run best-shot capture for it."""
        self.captured.pop(angle, None)
        self.review_pending = False
        self.finished = False
        self._prev_center = None
        self._reset_burst()

    def retake_all(self) -> None:
        """Discard all captured angles and restart sequential 1-Go capture."""
        self.captured.clear()
        self.review_pending = False
        self.finished = False
        self._prev_center = None
        self._reset_burst()

    def _current_target_angle(self) -> Optional[str]:
        for angle in ANGLE_ORDER:
            if angle not in self.captured:
                return angle
        return None

    def process_frame(self, frame_bgr: np.ndarray) -> np.ndarray:
        """Analyze full frame for FIQA + steadiness + best-shot burst and draw HUD."""
        display = frame_bgr.copy()
        h, w = display.shape[:2]

        if self.cancelled:
            return display

        if self.review_pending:
            overlay = display.copy()
            cv2.rectangle(overlay, (0, 0), (w, h), (14, 18, 26), -1)
            cv2.addWeighted(overlay, 0.72, display, 0.28, 0, display)
            cv2.putText(
                display,
                "Reviewing captured FaceID angles...",
                (max(20, w // 2 - 190), h // 2),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.75,
                (235, 242, 255),
                2,
                cv2.LINE_AA,
            )
            return display

        t_start = time.perf_counter()
        faces = _detect_faces_lightweight(self._database, frame_bgr)
        now = time.monotonic()

        snap = self._config.get_snapshot()
        min_face_px = int(snap.get("enroll_min_face_px", ENROLL_MIN_FACE_PX))
        min_det_score = float(snap.get("enroll_min_det_score", ENROLL_MIN_DET_SCORE))
        min_luma = float(snap.get("enroll_min_luma", ENROLL_MIN_LUMA))
        max_luma = float(snap.get("enroll_max_luma", ENROLL_MAX_LUMA))
        min_sharpness = float(snap.get("enroll_min_sharpness", ENROLL_MIN_SHARPNESS))
        max_shift_px = float(snap.get("enroll_max_center_shift_px", ENROLL_MAX_CENTER_SHIFT_PX))
        burst_seconds = max(0.4, float(snap.get("enroll_burst_seconds", ENROLL_BURST_SECONDS)))

        current_angle = self._current_target_angle()
        min_label = f"{min_sharpness:.0f}" if min_sharpness > 0.0 else "OFF"
        yaw_text = "Yaw: --"
        sharp_text = f"Sharp: -- / Min: {min_label}"
        coach_text = "Look at camera"
        coach_color = (80, 205, 255)
        box_color = COLOR_HUD_ACCENT

        force_snap = self._force_snap_requested
        self._force_snap_requested = False

        if current_angle is not None:
            if len(faces) == 0:
                self._prev_center = None
                coach_text = "No face detected"
                coach_color = (90, 120, 255)
                if force_snap:
                    self._log("Manual Snap skipped: No face detected in frame.")
                if self._burst_angle and (now - self._burst_last_valid_ts) > 0.55:
                    self._reset_burst()
            elif len(faces) > 1:
                self._prev_center = None
                coach_text = "Only 1 face in frame"
                coach_color = (70, 70, 255)
                if force_snap:
                    self._log("Manual Snap skipped: Multiple faces detected in frame.")
                for f in faces:
                    fx1, fy1, fx2, fy2 = [int(v) for v in f.bbox[:4]]
                    cv2.rectangle(display, (fx1, fy1), (fx2, fy2), (70, 70, 255), 2)
                if self._burst_angle and (now - self._burst_last_valid_ts) > 0.55:
                    self._reset_burst()
            else:
                face = faces[0]
                yaw, yaw_src = estimate_face_yaw(face)
                yaw_text = f"Yaw: {yaw:+.1f}d ({yaw_src})"

                fiqa = assess_face_quality(
                    frame_bgr=frame_bgr,
                    face=face,
                    min_face_px=min_face_px,
                    min_det_score=min_det_score,
                    min_luma=min_luma,
                    max_luma=max_luma,
                    min_sharpness=min_sharpness,
                )

                if force_snap:
                    manual_candidate = CapturedAngle(
                        angle=current_angle,
                        frame_bgr=frame_bgr.copy(),
                        sharpness=fiqa.sharpness,
                        yaw=yaw,
                        det_score=fiqa.det_score,
                        mean_luma=fiqa.mean_luma,
                    )
                    verified_face = self._database.extract_largest_face(manual_candidate.frame_bgr)
                    if (
                        verified_face is not None
                        and getattr(verified_face, "embedding", None) is not None
                    ):
                        self.captured[current_angle] = manual_candidate
                        self._log(
                            f"Manual Snap captured '{current_angle}' for '{self.person_name}' "
                            f"(sharp={manual_candidate.sharpness:.1f}, yaw={manual_candidate.yaw:+.1f}d)."
                        )
                        self._reset_burst()
                        self._prev_center = None
                        if len(self.captured) == len(ANGLE_ORDER):
                            self.review_pending = True
                            self._on_ready_for_review(dict(self.captured))
                        return display
                    else:
                        self._log(
                            f"Manual Snap for '{current_angle}' failed ArcFace embedding check — hold face visible."
                        )

                if self._prev_center is not None:
                    shift = math.hypot(
                        fiqa.center[0] - self._prev_center[0],
                        fiqa.center[1] - self._prev_center[1],
                    )
                    is_steady = shift <= max_shift_px
                else:
                    is_steady = False
                self._prev_center = fiqa.center

                angle_ok, angle_hint = _check_target_angle(current_angle, yaw)

                if not fiqa.passed:
                    coach_text = fiqa.reason
                    coach_color = (70, 145, 255)
                    box_color = (0, 165, 255)
                elif not angle_ok:
                    coach_text = angle_hint
                    coach_color = (80, 215, 255)
                    box_color = (0, 215, 255)
                elif not is_steady:
                    coach_text = "Hold steady to lock..."
                    coach_color = (80, 215, 255)
                    box_color = (0, 215, 255)
                else:
                    # All checks passed: open or update 1.2s best-shot burst
                    candidate = CapturedAngle(
                        angle=current_angle,
                        frame_bgr=frame_bgr.copy(),
                        sharpness=fiqa.sharpness,
                        yaw=yaw,
                        det_score=fiqa.det_score,
                        mean_luma=fiqa.mean_luma,
                    )
                    if self._burst_angle != current_angle:
                        self._burst_angle = current_angle
                        self._burst_start_ts = now
                        self._burst_last_valid_ts = now
                        self._burst_best = candidate
                    else:
                        self._burst_last_valid_ts = now
                        if self._burst_best is None or candidate.sharpness > self._burst_best.sharpness:
                            self._burst_best = candidate

                    coach_text = "Capturing sharpest frame..."
                    coach_color = (80, 235, 110)
                    box_color = (70, 220, 80)

                if self._burst_angle == current_angle and self._burst_best is not None:
                    sharp_text = (
                        f"Sharp: {fiqa.sharpness:.0f} | Best: {self._burst_best.sharpness:.0f} / Min: {min_label}"
                    )
                else:
                    sharp_text = f"Sharp: {fiqa.sharpness:.0f} / Min: {min_label}"

                x1, y1, x2, y2 = fiqa.bbox
                cv2.rectangle(display, (x1, y1), (x2, y2), box_color, 2)

                # Evaluate burst completion or stale-burst abort
                if self._burst_angle == current_angle:
                    if (now - self._burst_last_valid_ts) > 0.55:
                        self._reset_burst()
                    elif (now - self._burst_start_ts) >= burst_seconds and self._burst_best is not None:
                        best = self._burst_best
                        # Verify ArcFace embedding ONLY on the single winning frame
                        verified_face = self._database.extract_largest_face(best.frame_bgr)
                        if (
                            verified_face is not None
                            and getattr(verified_face, "embedding", None) is not None
                        ):
                            self.captured[current_angle] = best
                            self._log(
                                f"FaceID locked '{current_angle}' for '{self.person_name}' "
                                f"(sharpness={best.sharpness:.1f}, yaw={best.yaw:+.1f}d, "
                                f"det={best.det_score:.2f})."
                            )
                            self._reset_burst()
                            self._prev_center = None

                            if len(self.captured) == len(ANGLE_ORDER):
                                self.review_pending = True
                                self._on_ready_for_review(dict(self.captured))
                        else:
                            self._log(
                                f"FaceID burst frame for '{current_angle}' failed ArcFace extraction — retrying."
                            )
                            self._reset_burst()
                            coach_text = "Face unclear — hold steady"

        self._last_latency_ms = (time.perf_counter() - t_start) * 1000.0

        # Draw upgraded dark HUD header
        hud_h = 128 if self._burst_angle else 104
        overlay = display.copy()
        cv2.rectangle(overlay, (0, 0), (w, hud_h), (16, 20, 28), -1)
        cv2.addWeighted(overlay, 0.80, display, 0.20, 0, display)

        step_label = (
            ANGLE_DISPLAY_LABELS[current_angle][0]
            if current_angle in ANGLE_DISPLAY_LABELS
            else "Review"
        )
        cv2.putText(
            display,
            f"FACEID SCAN: {self.person_name}  |  Step: {step_label}",
            (14, 24),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.60,
            (240, 245, 255),
            2,
            cv2.LINE_AA,
        )

        # Live yaw, sharpness & latency readout
        metrics_line = f"{yaw_text}   |   {sharp_text}   |   {self._last_latency_ms:.0f} ms"
        cv2.putText(
            display,
            metrics_line,
            (14, 48),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.48,
            (185, 215, 245),
            1,
            cv2.LINE_AA,
        )

        # Coaching line
        cv2.putText(
            display,
            coach_text,
            (14, 72),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            coach_color,
            2,
            cv2.LINE_AA,
        )

        # Step checklist badges
        bx = 14
        for idx, key in enumerate(ANGLE_ORDER, start=1):
            done = key in self.captured
            active = key == current_angle
            if done:
                color = (70, 225, 95)
                prefix = "[OK]"
            elif active:
                color = (90, 205, 255)
                prefix = "[>>]"
            else:
                color = (115, 130, 150)
                prefix = "[  ]"
            text = f"{prefix} {idx}/3 {key.upper()}"
            cv2.putText(
                display,
                text,
                (bx, 96),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.47,
                color,
                2 if (done or active) else 1,
                cv2.LINE_AA,
            )
            bx += 145

        # Best-shot burst countdown progress bar
        if self._burst_angle and self._burst_best is not None:
            elapsed = max(0.0, now - self._burst_start_ts)
            progress = min(1.0, elapsed / burst_seconds)
            remaining = max(0.0, burst_seconds - elapsed)

            bar_x1, bar_y1 = 14, 108
            bar_x2, bar_y2 = max(240, w - 210), 120
            cv2.rectangle(display, (bar_x1, bar_y1), (bar_x2, bar_y2), (45, 55, 72), -1)
            fill_x = bar_x1 + int((bar_x2 - bar_x1) * progress)
            cv2.rectangle(display, (bar_x1, bar_y1), (fill_x, bar_y2), (70, 225, 95), -1)
            cv2.rectangle(display, (bar_x1, bar_y1), (bar_x2, bar_y2), (95, 115, 145), 1)
            cv2.putText(
                display,
                f"{remaining:.1f}s | Best: {self._burst_best.sharpness:.0f}",
                (bar_x2 + 10, bar_y2 - 1),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.46,
                (170, 245, 185),
                1,
                cv2.LINE_AA,
            )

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

        ensure_trimmed_face_app(self._database, log_cb=self._log)
        return True

    def reset_tracks(self) -> None:
        """Clear active track state (e.g., when switching modes or finishing enrollment)."""
        with self._lock:
            self._tracks.clear()

    def start_enrollment(
        self,
        person_name: str,
        custom_message: Optional[str],
        on_ready_for_review: Callable[[dict[str, CapturedAngle]], None],
    ) -> None:
        """Enter 1-Go 3-Angle FaceID enrollment mode (pauses YOLO11n tracking)."""
        with self._lock:
            self._tracks.clear()
            self._enrollment = FaceEnrollmentSession(
                person_name=person_name,
                custom_message=custom_message,
                config=self._config,
                database=self._database,
                on_ready_for_review=on_ready_for_review,
                log_callback=self._log_cb,
            )

    def retake_enrollment_angle(self, angle: str) -> None:
        """Discard a single angle and resume scanning for it."""
        with self._lock:
            if self._enrollment is not None:
                self._enrollment.retake_angle(angle)

    def retake_all_enrollment(self) -> None:
        """Discard all captured angles and restart the 1-Go FaceID scan."""
        with self._lock:
            if self._enrollment is not None:
                self._enrollment.retake_all()

    def snap_current_enrollment_angle(self) -> None:
        """Trigger immediate manual capture of the active FaceID angle."""
        with self._lock:
            if self._enrollment is not None and not self._enrollment.review_pending:
                self._enrollment.request_manual_snap()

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
        active_person_conf = float(
            snap.get("sentry_person_conf", SENTRY_PERSON_CONF)
            if mode == "sentry"
            else snap.get("watchlist_person_conf", WATCHLIST_PERSON_CONF)
        )
        yolo_imgsz = int(snap.get("yolo_imgsz", YOLO_IMGSZ))
        if yolo_imgsz not in YOLO_IMGSZ_OPTIONS:
            yolo_imgsz = YOLO_IMGSZ
        min_track_frames = max(1, int(snap.get("min_person_track_frames", MIN_PERSON_TRACK_FRAMES)))
        min_area_ratio = max(0.001, float(snap.get("min_person_box_area_ratio", MIN_PERSON_BOX_AREA_RATIO)))
        now = time.monotonic()

        # --- Stage 1: YOLO11n + ByteTrack (person only) ---
        results = self._yolo.track(
            frame_bgr,
            persist=True,
            tracker="bytetrack.yaml",
            classes=[0],
            conf=active_person_conf,
            imgsz=yolo_imgsz,
            verbose=False,
        )

        fh, fw = frame_bgr.shape[:2]
        min_box_area = min_area_ratio * float(fw * fh)
        seen_ids: set[int] = set()
        active_tracks: list[TrackState] = []

        with self._lock:
            if results and len(results) > 0 and results[0].boxes is not None:
                boxes = results[0].boxes
                xyxy_list = boxes.xyxy.cpu().numpy() if boxes.xyxy is not None else []
                conf_list = (
                    boxes.conf.cpu().tolist()
                    if getattr(boxes, "conf", None) is not None
                    else [active_person_conf] * len(xyxy_list)
                )
                ids_list = (
                    boxes.id.int().cpu().tolist()
                    if boxes.id is not None
                    else [None] * len(xyxy_list)
                )

                for coords, raw_id, raw_conf in zip(xyxy_list, ids_list, conf_list):
                    if raw_id is None:
                        continue
                    tid = int(raw_id)
                    x1 = max(0, min(fw - 1, int(coords[0])))
                    y1 = max(0, min(fh - 1, int(coords[1])))
                    x2 = max(x1 + 1, min(fw, int(coords[2])))
                    y2 = max(y1 + 1, min(fh, int(coords[3])))

                    box_area = float((x2 - x1) * (y2 - y1))
                    if box_area < min_box_area:
                        continue

                    p_conf = float(raw_conf)
                    seen_ids.add(tid)

                    track = self._tracks.get(tid)
                    if track is None:
                        track = TrackState(
                            track_id=tid,
                            status="UNKNOWN",
                            person_conf=p_conf,
                            first_seen=now,
                            last_seen=now,
                            bbox=(x1, y1, x2, y2),
                            consecutive_hits=1,
                            missed_frames=0,
                            confirmed=(1 >= min_track_frames),
                        )
                        self._tracks[tid] = track
                    else:
                        track.last_seen = now
                        track.bbox = (x1, y1, x2, y2)
                        track.person_conf = p_conf
                        track.missed_frames = 0
                        track.consecutive_hits += 1
                        if not track.confirmed and track.consecutive_hits >= min_track_frames:
                            track.confirmed = True
                            track.first_seen = now

                    if track.confirmed:
                        active_tracks.append(track)

            # Drop unconfirmed flickering tracks immediately; allow small miss grace on confirmed tracks
            stale_ids: list[int] = []
            for tid, tr in self._tracks.items():
                if tid in seen_ids:
                    continue
                if not tr.confirmed:
                    stale_ids.append(tid)
                else:
                    tr.missed_frames += 1
                    if tr.missed_frames > 3 and (now - tr.last_seen) > 1.5:
                        stale_ids.append(tid)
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
                person_conf=t.person_conf,
                last_face_check=t.last_face_check,
                first_seen=t.first_seen,
                last_seen=t.last_seen,
                bbox=t.bbox,
                arcface_cached=t.arcface_cached,
                consecutive_hits=t.consecutive_hits,
                missed_frames=t.missed_frames,
                confirmed=t.confirmed,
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
                label = f"ID #{tr.track_id} {tr.name} {tr.score:.2f} [P:{tr.person_conf:.2f}]"
                if tr.arcface_cached:
                    label += " (cached)"
            elif tr.status == "TARGET":
                color = COLOR_TARGET
                label = f"ID #{tr.track_id} TARGET: {tr.name} {tr.score:.2f} [P:{tr.person_conf:.2f}]"
                if tr.arcface_cached:
                    label += " (cached)"
            else:
                if mode == "sentry" and (now - tr.first_seen) >= sentry_grace:
                    color = COLOR_TARGET
                    label = f"ID #{tr.track_id} INTRUDER [P:{tr.person_conf:.2f}]"
                else:
                    color = COLOR_UNKNOWN
                    label = f"ID #{tr.track_id} Unknown [P:{tr.person_conf:.2f}]"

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
