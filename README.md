# Sentra — Identity-Aware Surveillance & Intruder Tracking System

Modular CPU-only Windows 11 desktop surveillance application powered by **YOLO11n + ByteTrack**, **InsightFace (`buffalo_l`, ONNXRuntime CPU)**, **FFmpeg H.264 MP4 encoding**, and **Meta WhatsApp Cloud API v25.0**.

## Project Layout

- `config.py` — Constants, directory paths (`known_faces/`, `recordings/`), atomic JSON persistence (`sentra_config.json`), and FFmpeg discovery.
- `database.py` — InsightFace `buffalo_l` face embedding database (L2-normalized 512-D ArcFace), 2-second folder watcher, and orphan custom-message pruning.
- `notifier.py` — Asynchronous Meta WhatsApp Cloud API v25.0 media upload & video alert dispatcher with explicit error-code logging (`190`, `131030`, `131047`, `#10`/`#200`, 16 MB cap).
- `recorder.py` — RAM pre-roll buffer, Watchlist/Sentry recording state machine (10s hold timer, tentative clip scrapping, 60s chunking), and FFmpeg H.264 encoder (CRF 28 with CRF 34 fallback under 15.5 MB).
- `tracker.py` — Two-stage person tracking (`YOLO11n` + `ByteTrack` at `imgsz=320`, throttled `ArcFace` on `UNKNOWN` tracks only, IoU > 0.35 ID-swap reset) and 1-Go 3-angle FaceID enrollment helper.
- `app.py` — Thread-safe dark Tkinter GUI (`root.after(0, ...)` updates).

## Setup & Startup Verification

1. Install dependencies in your Python environment (e.g., `Sentra` conda env):
   ```powershell
   pip install -r requirements.txt
   ```
2. Run Sentra:
   ```powershell
   python app.py
   ```
3. On launch, Sentra prints and logs a startup check confirming:
   - **FFmpeg availability** (system `PATH` via `shutil.which("ffmpeg")` or automatic fallback to `imageio-ffmpeg`)
   - **Local webcam index `0`** (`cv2.VideoCapture(0)`)
4. Configure your Meta WhatsApp Cloud API v25.0 **Permanent Access Token** and **Phone Number ID** in **Settings**, and add recipient numbers in **Alert Recipients** (`+CountryCode` format).
