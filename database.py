"""
database.py — InsightFace (buffalo_l) face embedding database and folder watcher.

Loads L2-normalized 512-D ArcFace embeddings from known_faces/<PersonName>/*.jpg,
auto-syncs folder additions/deletions every 2 seconds in a background thread, and
prunes orphaned custom alert messages from sentra_config.json when folders are deleted.
"""

from __future__ import annotations

import re
import threading
import time
from pathlib import Path
from typing import Any, Callable, Optional, Sequence, Union

import cv2
import numpy as np

from config import (
    FOLDER_SYNC_INTERVAL_SECONDS,
    INSIGHTFACE_DET_SIZE,
    INSIGHTFACE_MODEL_NAME,
    KNOWN_FACES_DIR,
    ConfigManager,
    sanitize_person_name,
)

SUPPORTED_IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def _read_image_unicode(path: Path) -> Optional[np.ndarray]:
    """Read an image file cleanly on Windows even if the path contains Unicode."""
    try:
        raw = np.fromfile(str(path), dtype=np.uint8)
        if raw.size == 0:
            return None
        return cv2.imdecode(raw, cv2.IMREAD_COLOR)
    except Exception:
        return None


def _write_image_unicode(path: Path, image_bgr: np.ndarray) -> bool:
    """Write a BGR image to disk as JPEG cleanly on Windows Unicode paths."""
    try:
        ext = path.suffix.lower() if path.suffix else ".jpg"
        ok, encoded = cv2.imencode(ext, image_bgr, [cv2.IMWRITE_JPEG_QUALITY, 95])
        if not ok:
            return False
        encoded.tofile(str(path))
        return True
    except Exception:
        return False


def l2_normalize(vec: np.ndarray) -> np.ndarray:
    """Return an L2-normalized float32 1-D embedding vector."""
    arr = np.asarray(vec, dtype=np.float32).reshape(-1)
    norm = float(np.linalg.norm(arr))
    if norm <= 1e-12:
        return arr
    return arr / norm


class FaceDatabase:
    """
    Thread-safe face database backed by InsightFace buffalo_l (ONNXRuntime CPU).

    Also hosts the shared thread-safe InsightFace FaceAnalysis instance so
    database indexing, Stage 2 track verification, and 1-Go FaceID enrollment
    share one model in RAM.
    """

    def __init__(
        self,
        config: ConfigManager,
        faces_dir: Path = KNOWN_FACES_DIR,
        log_callback: Optional[Callable[[str], None]] = None,
        sync_callback: Optional[Callable[[int, int], None]] = None,
    ) -> None:
        self._config = config
        self._faces_dir = Path(faces_dir)
        self._faces_dir.mkdir(parents=True, exist_ok=True)
        self._log_cb = log_callback
        self._sync_cb = sync_callback

        self._db_lock = threading.RLock()
        self._analyzer_lock = threading.Lock()
        self._face_app: Any = None
        self._model_error: Optional[str] = None

        # {person_name: np.ndarray of shape (N, 512), float32, L2-normalized}
        self._identities: dict[str, np.ndarray] = {}
        # Cache embeddings by (file_path_str -> (mtime_ns, size, normalized_embedding))
        self._file_cache: dict[str, tuple[int, int, np.ndarray]] = {}
        self._last_disk_signature: Optional[dict[str, tuple[int, int]]] = None
        self._last_person_folders: set[str] = set()

        self._stop_event = threading.Event()
        self._force_sync_event = threading.Event()
        self._sync_thread: Optional[threading.Thread] = None

    def _log(self, message: str) -> None:
        if self._log_cb:
            self._log_cb(message)

    def initialize_model(self) -> bool:
        """Load InsightFace buffalo_l with ONNXRuntime CPUExecutionProvider."""
        with self._analyzer_lock:
            if self._face_app is not None:
                return True
            try:
                from insightface.app import FaceAnalysis  # type: ignore

                app = FaceAnalysis(
                    name=INSIGHTFACE_MODEL_NAME,
                    providers=["CPUExecutionProvider"],
                )
                app.prepare(ctx_id=-1, det_size=INSIGHTFACE_DET_SIZE)
                self._face_app = app
                self._model_error = None
                self._log(
                    f"InsightFace '{INSIGHTFACE_MODEL_NAME}' initialized "
                    f"(CPUExecutionProvider, det_size={INSIGHTFACE_DET_SIZE})."
                )
                return True
            except Exception as exc:
                self._model_error = str(exc)
                self._log(f"ERROR: Failed to initialize InsightFace buffalo_l: {exc}")
                return False

    @property
    def is_ready(self) -> bool:
        return self._face_app is not None

    @property
    def model_error(self) -> Optional[str]:
        return self._model_error

    def detect_faces(self, image_bgr: np.ndarray) -> list[Any]:
        """Run thread-safe InsightFace detection + ArcFace extraction on a BGR image."""
        if self._face_app is None:
            if not self.initialize_model():
                return []
        if image_bgr is None or image_bgr.size == 0:
            return []
        with self._analyzer_lock:
            try:
                return list(self._face_app.get(image_bgr))
            except Exception:
                return []

    def extract_largest_face(self, image_bgr: np.ndarray) -> Optional[Any]:
        """Detect faces and return the largest face object (by bounding box area)."""
        faces = self.detect_faces(image_bgr)
        if not faces:
            return None
        return max(
            faces,
            key=lambda f: float(max(0.0, f.bbox[2] - f.bbox[0]) * max(0.0, f.bbox[3] - f.bbox[1])),
        )

    def start_auto_sync(self) -> None:
        """Perform an initial sync and launch the 2-second background folder watcher."""
        if self._sync_thread and self._sync_thread.is_alive():
            return
        self._stop_event.clear()
        self.sync_from_disk(force=True)
        self._sync_thread = threading.Thread(
            target=self._watcher_loop,
            name="Sentra-FolderSync",
            daemon=True,
        )
        self._sync_thread.start()

    def stop_auto_sync(self) -> None:
        """Stop the background folder watcher cleanly."""
        self._stop_event.set()
        self._force_sync_event.set()
        if self._sync_thread and self._sync_thread.is_alive():
            self._sync_thread.join(timeout=3.0)

    def reload_now(self) -> None:
        """Force an immediate synchronous reload from known_faces/."""
        self.sync_from_disk(force=True)

    def _watcher_loop(self) -> None:
        while not self._stop_event.is_set():
            triggered = self._force_sync_event.wait(timeout=FOLDER_SYNC_INTERVAL_SECONDS)
            if self._stop_event.is_set():
                break
            if triggered:
                self._force_sync_event.clear()
            self.sync_from_disk(force=False)

    def _scan_disk_state(self) -> tuple[set[str], dict[str, list[Path]], dict[str, tuple[int, int]]]:
        """Scan known_faces/<PersonName>/*.jpg and build file mtime/size signatures."""
        self._faces_dir.mkdir(parents=True, exist_ok=True)
        person_folders: set[str] = set()
        person_files: dict[str, list[Path]] = {}
        signatures: dict[str, tuple[int, int]] = {}

        for entry in sorted(self._faces_dir.iterdir(), key=lambda p: p.name.lower()):
            if not entry.is_dir():
                continue
            person_name = entry.name
            person_folders.add(person_name)
            files: list[Path] = []
            for img_path in sorted(entry.iterdir(), key=lambda p: p.name.lower()):
                if not img_path.is_file():
                    continue
                if img_path.suffix.lower() not in SUPPORTED_IMAGE_EXTENSIONS:
                    continue
                try:
                    stat = img_path.stat()
                except OSError:
                    continue
                files.append(img_path)
                signatures[str(img_path)] = (stat.st_mtime_ns, stat.st_size)
            person_files[person_name] = files

        return person_folders, person_files, signatures

    def sync_from_disk(self, force: bool = False) -> None:
        """
        Synchronize in-memory embeddings with known_faces/ on disk.

        Detects added/modified/deleted images and deleted person folders,
        and prunes orphaned custom alert messages from config.
        """
        person_folders, person_files, signatures = self._scan_disk_state()

        if (
            not force
            and self._last_disk_signature == signatures
            and self._last_person_folders == person_folders
        ):
            return

        added_folders = sorted(person_folders - self._last_person_folders)
        removed_folders = sorted(self._last_person_folders - person_folders)

        # Ensure model is loaded if there are images to index
        if signatures and self._face_app is None:
            if not self.initialize_model():
                return

        new_cache: dict[str, tuple[int, int, np.ndarray]] = {}
        new_identities: dict[str, np.ndarray] = {}

        for person_name, files in person_files.items():
            embeddings: list[np.ndarray] = []
            for img_path in files:
                key = str(img_path)
                sig = signatures[key]
                cached = self._file_cache.get(key)
                if cached and cached[0] == sig[0] and cached[1] == sig[1]:
                    emb = cached[2]
                else:
                    img = _read_image_unicode(img_path)
                    if img is None:
                        continue
                    face = self.extract_largest_face(img)
                    if face is None or getattr(face, "embedding", None) is None:
                        self._log(f"Face DB warning: No face found in {person_name}/{img_path.name}")
                        continue
                    emb = l2_normalize(face.embedding)
                new_cache[key] = (sig[0], sig[1], emb)
                embeddings.append(emb)

            if embeddings:
                new_identities[person_name] = np.vstack(embeddings).astype(np.float32)

        with self._db_lock:
            self._file_cache = new_cache
            self._identities = new_identities
            self._last_disk_signature = signatures
            self._last_person_folders = person_folders

        # Prune custom messages whose person folders were deleted
        pruned = self._config.prune_orphaned_custom_messages(person_folders)

        total_people = len(new_identities)
        total_embs = sum(arr.shape[0] for arr in new_identities.values())

        if removed_folders:
            self._log(
                f"Folder sync: Removed {', '.join(removed_folders)} "
                f"(active identities: {total_people})."
            )
        if added_folders and not force:
            self._log(
                f"Folder sync: Added {', '.join(added_folders)} "
                f"(active identities: {total_people})."
            )
        if pruned:
            self._log(f"Pruned orphaned custom alert message(s) for: {', '.join(pruned)}")
        if force or added_folders or removed_folders:
            if self._sync_cb:
                self._sync_cb(total_people, total_embs)

    def get_stats(self) -> tuple[int, int]:
        """Return (num_people, total_embeddings) safely."""
        with self._db_lock:
            people = len(self._identities)
            embs = sum(arr.shape[0] for arr in self._identities.values())
            return people, embs

    def list_identities(self) -> list[str]:
        """Return sorted list of loaded person names."""
        with self._db_lock:
            return sorted(self._identities.keys())

    def match_embedding(
        self,
        embedding: np.ndarray,
        threshold: float,
    ) -> tuple[Optional[str], float]:
        """
        Match a 512-D ArcFace embedding against enrolled identities via cosine similarity.

        Returns (matched_name, best_score) where matched_name is None if below threshold.
        """
        query = l2_normalize(embedding)
        with self._db_lock:
            if not self._identities:
                return None, 0.0

            best_name: Optional[str] = None
            best_score = -1.0
            for person_name, matrix in self._identities.items():
                sims = matrix @ query
                person_max = float(np.max(sims))
                if person_max > best_score:
                    best_score = person_max
                    best_name = person_name

        if best_name is not None and best_score >= threshold:
            return best_name, best_score
        return None, max(0.0, best_score)

    @staticmethod
    def _next_unique_jpg_path(person_dir: Path, tag: str) -> Path:
        """Return a unique JPEG path inside person_dir so existing shots are never overwritten."""
        safe_tag = re.sub(r"[^a-zA-Z0-9_-]", "_", (tag or "shot").strip()).strip("_") or "shot"
        idx = 1
        while True:
            candidate = person_dir / f"{safe_tag}_{idx:02d}.jpg"
            if not candidate.exists():
                return candidate
            idx += 1

    def save_enrolled_angles(
        self,
        raw_name: str,
        angle_frames_bgr: Union[dict[str, np.ndarray], Sequence[tuple[str, np.ndarray]]],
        custom_message: Optional[str] = None,
    ) -> tuple[bool, str]:
        """
        Append captured FaceID frames to known_faces/<PersonName>/ with unique filenames
        (e.g., front_01.jpg, left_01.jpg, up_01.jpg) and reload the ArcFace database.
        """
        person_name = sanitize_person_name(raw_name)
        if not person_name:
            return False, "Invalid person name."

        person_dir = self._faces_dir / person_name
        person_dir.mkdir(parents=True, exist_ok=True)

        items = (
            list(angle_frames_bgr.items())
            if isinstance(angle_frames_bgr, dict)
            else list(angle_frames_bgr)
        )

        saved_count = 0
        for angle_key, frame in items:
            out_path = self._next_unique_jpg_path(person_dir, str(angle_key))
            if _write_image_unicode(out_path, frame):
                saved_count += 1

        if saved_count == 0:
            return False, "Failed to write enrolled face images to disk."

        if custom_message is not None and custom_message.strip():
            self._config.set_custom_message(person_name, custom_message)

        self.reload_now()
        people, embs = self.get_stats()
        person_embs = self._identities.get(person_name)
        total_for_person = int(person_embs.shape[0]) if person_embs is not None else saved_count
        return (
            True,
            f"Saved {saved_count} shot(s) for '{person_name}' "
            f"(total references: {total_for_person}; DB: {people} people / {embs} embeddings).",
        )

    def enroll_from_image_files(
        self,
        raw_name: str,
        image_paths: Sequence[str],
        custom_message: Optional[str] = None,
    ) -> tuple[bool, str, int, list[str]]:
        """
        Validate one or more static image files, append valid faces into
        known_faces/<PersonName>/ with unique names, and reload the database once.
        """
        person_name = sanitize_person_name(raw_name)
        if not person_name:
            return False, "Invalid person name.", 0, []
        if not image_paths:
            return False, "No image files selected.", 0, []

        person_dir = self._faces_dir / person_name
        person_dir.mkdir(parents=True, exist_ok=True)

        saved_count = 0
        skipped: list[str] = []

        for raw_path in image_paths:
            src = Path(raw_path)
            if not src.exists():
                skipped.append(f"{src.name} (missing)")
                continue

            img = _read_image_unicode(src)
            if img is None:
                skipped.append(f"{src.name} (unreadable)")
                continue

            face = self.extract_largest_face(img)
            if face is None or getattr(face, "embedding", None) is None:
                skipped.append(f"{src.name} (no face detected)")
                self._log(f"Image Enroll skipped {src.name}: no detectable face.")
                continue

            stem = sanitize_person_name(src.stem) or "photo"
            dest = self._next_unique_jpg_path(person_dir, stem)
            if not _write_image_unicode(dest, img):
                skipped.append(f"{src.name} (write error)")
                continue
            saved_count += 1

        if saved_count == 0:
            detail = f" Skipped: {', '.join(skipped)}" if skipped else ""
            return False, f"No valid face images could be enrolled.{detail}", 0, skipped

        if custom_message is not None and custom_message.strip():
            self._config.set_custom_message(person_name, custom_message)

        self.reload_now()
        msg = f"Added {saved_count} image(s) to '{person_name}'."
        if skipped:
            msg += f" Skipped {len(skipped)}: {', '.join(skipped)}."
        return True, msg, saved_count, skipped

    def enroll_from_image_file(
        self,
        raw_name: str,
        image_path: str,
        custom_message: Optional[str] = None,
    ) -> tuple[bool, str]:
        """Validate a single static image file, copy into known_faces/, and reload."""
        ok, msg, _saved, _skipped = self.enroll_from_image_files(
            raw_name=raw_name,
            image_paths=[image_path],
            custom_message=custom_message,
        )
        return ok, msg
