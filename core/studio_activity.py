"""Live Studio Activity Feed (`core/studio_activity.py`).

Provides a lightweight, thread-safe, GCS-backed milestone stream (`studio/live_activity.json`) so the
Director ALWAYS sees what the studio is actually doing right now — whether local Captains are editing
their own code, Cloud Build is auto-deploying upgraded Captain files, or Cloud Run NVIDIA L4 GPU is
inside Layer 2 (3D World), Layer 3 (Color DI), Layer 4 (Captions), or Layer 5 (Blind Critic).
"""

from __future__ import annotations

import threading
from datetime import datetime, timezone
from typing import Any

from core.config import OCCSettings
from core.storage import StorageBackend

LIVE_ACTIVITY_KEY = "studio/live_activity.json"
_LOCK = threading.Lock()


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def load_studio_activity(settings: OCCSettings, storage: StorageBackend) -> dict[str, Any]:
    if not storage.exists(settings.bucket_proxies, LIVE_ACTIVITY_KEY):
        return {
            "status": "idle",
            "active_phase": "Idle",
            "active_detail": "Studio standing by.",
            "active_node_id": "",
            "execution_name": "",
            "started_at": "",
            "updated_at": "",
            "events": [],
        }
    try:
        data = storage.get_json(settings.bucket_proxies, LIVE_ACTIVITY_KEY)
        if isinstance(data, dict):
            return data
    except Exception:
        pass
    return {
        "status": "idle",
        "active_phase": "Idle",
        "active_detail": "Studio standing by.",
        "active_node_id": "",
        "execution_name": "",
        "started_at": "",
        "updated_at": "",
        "events": [],
    }


def record_studio_activity(
    *,
    settings: OCCSettings,
    storage: StorageBackend,
    phase: str,
    message: str,
    status: str = "running",
    node_id: str = "",
    execution_name: str | None = None,
    level: str = "info",
    reset_events: bool = False,
) -> dict[str, Any]:
    """Append a real human-readable milestone to `studio/live_activity.json` (never raises)."""
    try:
        with _LOCK:
            cur = {} if reset_events else load_studio_activity(settings, storage)
            now = _now_iso()
            events = [] if reset_events else list(cur.get("events") or [])
            events.append(
                {
                    "ts": now,
                    "phase": phase,
                    "node_id": node_id,
                    "message": message,
                    "level": level,
                }
            )
            payload: dict[str, Any] = {
                "status": status,
                "active_phase": phase,
                "active_detail": message,
                "active_node_id": node_id,
                "execution_name": (
                    execution_name
                    if execution_name is not None
                    else str(cur.get("execution_name") or "")
                ),
                "started_at": now if reset_events or not cur.get("started_at") else str(cur.get("started_at")),
                "updated_at": now,
                "events": events[-30:],
            }
            storage.put_json(payload, settings.bucket_proxies, LIVE_ACTIVITY_KEY)
            return payload
    except Exception:
        return {}
