"""
database.py — InsightFace (buffalo_l) face embedding database and folder watcher.

Loads L2-normalized 512-D ArcFace embeddings from known_faces/<PersonName>/*.jpg,
auto-syncs folder additions/deletions every 2 seconds in a background thread, and
prunes orphaned custom alert messages from sentra_config.json when folders are deleted.
"""

from __future__ import annotations

import threading
import time
from pathlib import Path
from typing import Any, Callable, Optional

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

    def save_enrolled_angles(
        self,
        raw_name: str,
        angle_frames_bgr: dict[str, np.ndarray],
        custom_message: Optional[str] = None,
    ) -> tuple[bool, str]:
        """
        Save captured 1-Go FaceID frames (front.jpg, left.jpg, right.jpg) and reload DB.
        """
        person_name = sanitize_person_name(raw_name)
        if not person_name:
            return False, "Invalid person name."

        person_dir = self._faces_dir / person_name
        person_dir.mkdir(parents=True, exist_ok=True)

        saved_count = 0
        for angle_key, frame in angle_frames_bgr.items():
            out_path = person_dir / f"{angle_key}.jpg"
            if _write_image_unicode(out_path, frame):
                saved_count += 1

        if saved_count == 0:
            return False, "Failed to write enrolled face images to disk."

        if custom_message is not None:
            self._config.set_custom_message(person_name, custom_message)

        self.reload_now()
        return True, f"Enrolled '{person_name}' with {saved_count} angle(s)."

    def enroll_from_image_file(
        self,
        raw_name: str,
        image_path: str,
        custom_message: Optional[str] = None,
    ) -> tuple[bool, str]:
        """Validate a static image file contains a face, copy into known_faces/, and reload."""
        person_name = sanitize_person_name(raw_name)
        if not person_name:
            return False, "Invalid person name."

        src = Path(image_path)
        if not src.exists():
            return False, "Selected image file does not exist."

        img = _read_image_unicode(src)
        if img is None:
            return False, "Could not decode the selected image file."

        face = self.extract_largest_face(img)
        if face is None or getattr(face, "embedding", None) is None:
            return False, "No detectable face found in the selected image."

        person_dir = self._faces_dir / person_name
        person_dir.mkdir(parents=True, exist_ok=True)

        stem = sanitize_person_name(src.stem) or "photo"
        dest = person_dir / f"{stem}.jpg"
        idx = 1
        while dest.exists():
            dest = person_dir / f"{stem}_{idx}.jpg"
            idx += 1

        if not _write_image_unicode(dest, img):
            return False, "Failed to save image into known_faces folder."

        if custom_message is not None and custom_message.strip():
            self._config.set_custom_message(person_name, custom_message)

        self.reload_now()
        return True, f"Enrolled '{person_name}' from {src.name}."
