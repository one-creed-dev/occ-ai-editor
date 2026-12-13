"""Non-blocking Async Job Queue with Live Stage Progress & GCP Cloud Run GPU Worker Hook (`v3.0`)."""

from __future__ import annotations

import threading
import uuid
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from typing import Any, Literal

from pydantic import BaseModel, Field

JobStatus = Literal["queued", "running", "completed", "failed"]


class BackgroundJobRecord(BaseModel):
    job_id: str
    kind: str
    project_id: str | None = None
    label: str = ""
    status: JobStatus = "queued"
    progress_pct: int = Field(default=0, ge=0, le=100)
    stage_message: str = "Queued..."
    result: dict[str, Any] | None = None
    error: str | None = None
    created_at: str = Field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    updated_at: str = Field(default_factory=lambda: datetime.now(timezone.utc).isoformat())


class StudioJobQueue:
    """Thread-pool async job manager so Studio swaps/3D renders stream live progress without blocking HTTP."""

    def __init__(self, max_workers: int = 2) -> None:
        self._pool = ThreadPoolExecutor(max_workers=max_workers, thread_name_prefix="occ_job")
        self._lock = threading.Lock()
        self._jobs: dict[str, BackgroundJobRecord] = {}

    def submit(
        self,
        *,
        kind: str,
        label: str,
        project_id: str | None,
        fn: Callable[[Callable[[int, str], None]], dict[str, Any]],
    ) -> BackgroundJobRecord:
        job_id = f"job_{uuid.uuid4().hex[:10]}"
        rec = BackgroundJobRecord(
            job_id=job_id,
            kind=kind,
            project_id=project_id,
            label=label,
            status="queued",
            progress_pct=5,
            stage_message=f"Starting {label}...",
        )
        with self._lock:
            self._jobs[job_id] = rec

        def _update(pct: int, msg: str) -> None:
            with self._lock:
                cur = self._jobs.get(job_id)
                if cur is not None:
                    cur.status = "running"
                    cur.progress_pct = max(0, min(99, int(pct)))
                    cur.stage_message = msg
                    cur.updated_at = datetime.now(timezone.utc).isoformat()

        def _runner() -> None:
            _update(10, f"Running {label}...")
            try:
                res = fn(_update)
                with self._lock:
                    cur = self._jobs[job_id]
                    cur.status = "completed"
                    cur.progress_pct = 100
                    cur.stage_message = f"Completed: {label}"
                    cur.result = res
                    cur.updated_at = datetime.now(timezone.utc).isoformat()
            except Exception as exc:
                with self._lock:
                    cur = self._jobs[job_id]
                    cur.status = "failed"
                    cur.error = str(exc)
                    cur.stage_message = f"Failed: {exc}"
                    cur.updated_at = datetime.now(timezone.utc).isoformat()

        self._pool.submit(_runner)
        return rec

    def get(self, job_id: str) -> BackgroundJobRecord | None:
        with self._lock:
            j = self._jobs.get(job_id)
            return j.model_copy(deep=True) if j else None

    def list_recent(self, limit: int = 20) -> list[BackgroundJobRecord]:
        with self._lock:
            items = sorted(self._jobs.values(), key=lambda x: x.created_at, reverse=True)
            return [x.model_copy(deep=True) for x in items[:limit]]
