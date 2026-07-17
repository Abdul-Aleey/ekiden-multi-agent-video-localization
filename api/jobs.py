"""In-memory job store for pipeline runs. No localStorage/sessionStorage per
REQUIREMENTS.md §6 -- this lives in server process memory only, which is fine
for a single-user local demo.
"""

from __future__ import annotations

import threading
import uuid
from dataclasses import dataclass, field

from backend.models import PipelineResult
from backend.pipeline import STEPS


@dataclass
class Job:
    id: str
    target_lang: str
    video_filename: str
    status: str = "running"  # running | completed | failed
    steps: dict = field(default_factory=lambda: {s: {"state": "pending", "preview": ""} for s in STEPS})
    error: str | None = None
    result: PipelineResult | None = None


_jobs: dict[str, Job] = {}
_lock = threading.Lock()


def create_job(target_lang: str, video_filename: str) -> Job:
    job = Job(id=uuid.uuid4().hex, target_lang=target_lang, video_filename=video_filename)
    with _lock:
        _jobs[job.id] = job
    return job


def get_job(job_id: str) -> Job | None:
    with _lock:
        return _jobs.get(job_id)


def update_step(job_id: str, step: str, state: str, preview: str = "") -> None:
    with _lock:
        job = _jobs.get(job_id)
        if job is not None:
            job.steps[step] = {"state": state, "preview": preview}


def set_completed(job_id: str, result: PipelineResult) -> None:
    with _lock:
        job = _jobs.get(job_id)
        if job is not None:
            job.status = "completed"
            job.result = result


def set_failed(job_id: str, error: str) -> None:
    with _lock:
        job = _jobs.get(job_id)
        if job is not None:
            job.status = "failed"
            job.error = error
