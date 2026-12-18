"""
notifier.py — Meta WhatsApp Cloud API (v25.0) background alert dispatcher.

Uploads finalized H.264 MP4 clips to POST https://graph.facebook.com/v25.0/{phone_id}/media
and dispatches video messages with captions to every enabled recipient via
POST https://graph.facebook.com/v25.0/{phone_id}/messages.
"""

from __future__ import annotations

import queue
import threading
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Callable, Optional

import requests

from config import (
    META_GRAPH_BASE_URL,
    META_HARD_LIMIT_BYTES,
    ConfigManager,
    phone_to_meta_wa_id,
)

# Meta Graph / WhatsApp Cloud API error code explanations
META_ERROR_DESCRIPTIONS: dict[int, str] = {
    10: "Permission denied (#10) — Check app permissions (whatsapp_business_messaging).",
    190: "Invalid or expired Access Token (190) — Update Permanent Access Token in Settings.",
    200: "Permission error (#200) — Token lacks whatsapp_business_messaging/management scope.",
    131030: "Recipient not in allowed test list (131030) — Add recipient in Meta Developer portal.",
    131047: "24-hour messaging window expired (131047) — Recipient must message your business number first.",
    131052: "Media download/upload error (131052) — File may be corrupted or exceed Meta's 16 MB cap.",
    131053: "Media upload error (131053) — Unsupported video format or exceeds Meta's 16 MB limit.",
}


class _SafeFormatDict(dict):
    """Fallback dict so unrecognized {placeholders} in custom templates never raise KeyError."""

    def __missing__(self, key: str) -> str:
        return "{" + key + "}"


@dataclass
class AlertJob:
    video_path: Path
    caption: str
    label: str = "Surveillance Alert"


def format_alert_caption(
    template: str,
    name: str,
    confidence: str,
    mode: str,
    duration: float,
    timestamp: Optional[datetime] = None,
) -> str:
    """Safely render an alert caption template with supported placeholders."""
    ts = (timestamp or datetime.now()).strftime("%Y-%m-%d %H:%M:%S")
    ctx = _SafeFormatDict(
        name=name,
        time=ts,
        confidence=confidence,
        mode=mode.upper(),
        duration=f"{duration:.1f}",
    )
    return template.format_map(ctx)


class WhatsAppNotifier:
    """Asynchronous Meta WhatsApp Cloud API v25.0 video alert dispatcher."""

    def __init__(
        self,
        config: ConfigManager,
        log_callback: Optional[Callable[[str], None]] = None,
    ) -> None:
        self._config = config
        self._log_cb = log_callback
        self._queue: queue.Queue[Optional[AlertJob]] = queue.Queue()
        self._stop_event = threading.Event()
        self._worker: Optional[threading.Thread] = None

    def _log(self, message: str) -> None:
        if self._log_cb:
            self._log_cb(message)

    def start(self) -> None:
        """Start the background Meta API dispatch thread."""
        if self._worker and self._worker.is_alive():
            return
        self._stop_event.clear()
        self._worker = threading.Thread(
            target=self._worker_loop,
            name="Sentra-WhatsAppNotifier",
            daemon=True,
        )
        self._worker.start()

    def stop(self) -> None:
        """Signal the dispatch worker to exit and wait briefly."""
        self._stop_event.set()
        self._queue.put(None)
        if self._worker and self._worker.is_alive():
            self._worker.join(timeout=4.0)

    def enqueue_video(self, video_path: Path, caption: str, label: str = "Alert") -> None:
        """Queue an encoded H.264 MP4 clip for WhatsApp delivery."""
        self._queue.put(AlertJob(video_path=Path(video_path), caption=caption, label=label))

    def _worker_loop(self) -> None:
        while not self._stop_event.is_set():
            try:
                job = self._queue.get(timeout=0.5)
            except queue.Empty:
                continue

            if job is None:
                self._queue.task_done()
                break

            try:
                self._dispatch_job(job)
            except Exception as exc:
                self._log(f"WhatsApp dispatch unexpected error: {exc}")
            finally:
                self._queue.task_done()

    def _dispatch_job(self, job: AlertJob) -> None:
        snap = self._config.get_snapshot()
        token = str(snap.get("meta_access_token", "") or "").strip()
        phone_id = str(snap.get("meta_phone_number_id", "") or "").strip()
        recipients = [
            r for r in snap.get("recipients", [])
            if isinstance(r, dict) and r.get("enabled", True) and r.get("phone")
        ]

        if not token:
            self._log(f"Meta API skipped ({job.label}): Access Token is empty in Settings.")
            return
        if not phone_id:
            self._log(f"Meta API skipped ({job.label}): Phone Number ID is empty in Settings.")
            return
        if not recipients:
            self._log(f"Meta API skipped ({job.label}): No enabled WhatsApp recipients configured.")
            return
        if not job.video_path.exists():
            self._log(f"Meta API error ({job.label}): Video file not found ({job.video_path.name}).")
            return

        file_size = job.video_path.stat().st_size
        if file_size > META_HARD_LIMIT_BYTES:
            size_mb = file_size / (1024 * 1024)
            self._log(
                f"Meta API blocked ({job.label}): {job.video_path.name} is {size_mb:.2f} MB, "
                "exceeding Meta's 16 MB hard video limit."
            )
            return

        media_id = self._upload_media(phone_id, token, job.video_path, job.label)
        if not media_id:
            return

        for rec in recipients:
            display_phone = str(rec.get("phone", ""))
            wa_to = phone_to_meta_wa_id(display_phone)
            if not wa_to:
                continue
            self._send_video_message(
                phone_id=phone_id,
                token=token,
                to_number=wa_to,
                display_phone=display_phone,
                media_id=media_id,
                caption=job.caption,
                label=job.label,
            )

    def _upload_media(
        self,
        phone_id: str,
        token: str,
        video_path: Path,
        label: str,
    ) -> Optional[str]:
        url = f"{META_GRAPH_BASE_URL}/{phone_id}/media"
        headers = {"Authorization": f"Bearer {token}"}
        size_mb = video_path.stat().st_size / (1024 * 1024)
        self._log(f"Meta v25.0 uploading {video_path.name} ({size_mb:.2f} MB)...")

        try:
            with video_path.open("rb") as fh:
                files = {"file": (video_path.name, fh, "video/mp4")}
                data = {"messaging_product": "whatsapp", "type": "video/mp4"}
                resp = requests.post(url, headers=headers, data=data, files=files, timeout=90)
        except requests.RequestException as exc:
            self._log(f"Meta upload network error ({label}): {exc}")
            return None

        if resp.status_code == 413:
            self._log(
                f"Meta upload rejected (HTTP 413 Payload Too Large) for {video_path.name}: "
                "Exceeds Meta 16 MB video limit."
            )
            return None

        if not resp.ok:
            self._log_meta_error(resp, f"Media upload ({label})")
            return None

        try:
            payload = resp.json()
        except ValueError:
            self._log(f"Meta upload invalid JSON response ({label}): {resp.text[:200]}")
            return None

        media_id = payload.get("id")
        if not media_id:
            self._log(f"Meta upload missing media id ({label}): {payload}")
            return None

        self._log(f"Meta media uploaded (media_id={media_id}).")
        return str(media_id)

    def _send_video_message(
        self,
        phone_id: str,
        token: str,
        to_number: str,
        display_phone: str,
        media_id: str,
        caption: str,
        label: str,
    ) -> bool:
        url = f"{META_GRAPH_BASE_URL}/{phone_id}/messages"
        headers = {
            "Authorization": f"Bearer {token}",
            "Content-Type": "application/json",
        }
        # WhatsApp video captions support up to 1024 characters
        trimmed_caption = caption[:1024]
        body: dict[str, Any] = {
            "messaging_product": "whatsapp",
            "recipient_type": "individual",
            "to": to_number,
            "type": "video",
            "video": {
                "id": media_id,
                "caption": trimmed_caption,
            },
        }

        try:
            resp = requests.post(url, headers=headers, json=body, timeout=45)
        except requests.RequestException as exc:
            self._log(f"Meta send network error to {display_phone} ({label}): {exc}")
            return False

        if not resp.ok:
            self._log_meta_error(resp, f"Send to {display_phone} ({label})")
            return False

        try:
            data = resp.json()
            msg_id = (data.get("messages") or [{}])[0].get("id", "unknown")
        except Exception:
            msg_id = "unknown"

        self._log(f"WhatsApp alert delivered to {display_phone} (wamid={msg_id}).")
        return True

    def _log_meta_error(self, resp: requests.Response, context: str) -> None:
        code_val: Optional[int] = None
        subcode_val: Optional[int] = None
        err_msg = resp.text[:300]
        details = ""

        try:
            err = resp.json().get("error", {})
            if isinstance(err, dict):
                raw_code = err.get("code")
                if raw_code is not None:
                    code_val = int(raw_code)
                raw_sub = err.get("error_subcode")
                if raw_sub is not None:
                    subcode_val = int(raw_sub)
                err_msg = str(err.get("message") or err_msg)
                err_data = err.get("error_data")
                if isinstance(err_data, dict):
                    details = str(err_data.get("details") or "")
        except Exception:
            pass

        hint = META_ERROR_DESCRIPTIONS.get(code_val, "") if code_val is not None else ""
        if "file size" in err_msg.lower() or "too large" in err_msg.lower():
            hint = hint or "Video exceeds Meta's 16 MB upload cap."

        parts = [f"Meta API ERROR [{context}] HTTP {resp.status_code}"]
        if code_val is not None:
            code_str = f"code={code_val}"
            if subcode_val is not None:
                code_str += f", subcode={subcode_val}"
            parts.append(code_str)
        parts.append(err_msg)
        if details:
            parts.append(f"details={details}")
        if hint:
            parts.append(f"-> {hint}")
        self._log(" | ".join(parts))
