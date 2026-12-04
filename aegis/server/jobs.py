"""Tiny in-process job runner. Heavy work is CPU/GPU-bound, so one worker thread keeps the machine responsive."""

from __future__ import annotations

import shutil
import threading
import time
import traceback
import uuid
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

from .. import config

_pool = ThreadPoolExecutor(max_workers=1)
_jobs: dict[str, "Job"] = {}
_lock = threading.Lock()


@dataclass
class Job:
    id: str
    kind: str
    dir: Path
    status: str = "queued"            # queued | running | done | error
    progress: float = 0.0
    message: str = "Queued"
    result: dict | None = None
    partial: dict | None = None       # interim result a running job publishes while it works (scan: the analysis layer)
    error: str | None = None
    files: dict[str, str] = field(default_factory=dict)      # public name -> file name inside dir
    created: float = field(default_factory=time.time)
    meta: dict = field(default_factory=dict)                 # server-side only (arrays, paths)

    def public(self) -> dict:
        return {"id": self.id, "kind": self.kind, "status": self.status, "progress": round(self.progress, 3),
                "message": self.message, "result": self.result, "partial": self.partial, "error": self.error,
                "files": {k: f"/api/jobs/{self.id}/files/{k}" for k in self.files}}

    def set(self, progress: float | None = None, message: str | None = None) -> None:
        if progress is not None:
            self.progress = float(min(1.0, max(0.0, progress)))
        if message:
            self.message = message


def create(kind: str) -> Job:
    config.ensure_dirs()
    jid = uuid.uuid4().hex[:12]
    d = config.JOBS_DIR / jid
    d.mkdir(parents=True, exist_ok=True)
    job = Job(jid, kind, d)
    with _lock:
        _jobs[jid] = job
    _gc()
    return job


def get(jid: str) -> Job | None:
    return _jobs.get(jid)


def submit(job: Job, fn: Callable[[Job], dict]) -> Job:
    def run() -> None:
        job.status = "running"
        job.message = "Starting"
        try:
            job.result = fn(job)
            job.status, job.progress, job.message = "done", 1.0, "Done"
        except Exception as e:  # surfaced to the UI as a readable error
            traceback.print_exc()
            job.status, job.error = "error", _friendly(e)
    _pool.submit(run)
    return job


def _friendly(e: Exception) -> str:
    if isinstance(e, (ValueError, FileNotFoundError, RuntimeError)):
        return str(e)
    return f"{type(e).__name__}: {e}"


def _gc(keep: int = 40) -> None:
    with _lock:
        if len(_jobs) <= keep:
            return
        old = sorted(_jobs.values(), key=lambda j: j.created)[:len(_jobs) - keep]
        for j in old:
            if j.status in ("done", "error"):
                shutil.rmtree(j.dir, ignore_errors=True)
                _jobs.pop(j.id, None)
