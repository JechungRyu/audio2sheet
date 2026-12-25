"""Single-worker FIFO job queue with on-disk status records."""
from __future__ import annotations

import copy
import json
import os
import sys
import threading
import uuid
from collections import deque
from dataclasses import asdict
from pathlib import Path

from backend.cache_cleanup import DEFAULT_LIMIT_BYTES, prune
from backend.runner import EXIT_CANCELLED, JobParams, RunContext, StageError, read_manifest, reprocess_pipeline, run_pipeline

TERMINAL = {"succeeded", "failed", "cancelled"}


class ReprocessError(ValueError):
    pass


class JobQueue:
    """Exactly one worker thread, so only one job ever uses the GPU."""

    def __init__(self, work_dir: Path, cache_limit_bytes: int = DEFAULT_LIMIT_BYTES) -> None:
        self.work_dir = work_dir.resolve()
        self.cache_limit_bytes = cache_limit_bytes
        self.jobs_dir = self.work_dir / "jobs"
        self.jobs_dir.mkdir(parents=True, exist_ok=True)
        self._condition = threading.Condition()
        self._jobs: dict[str, dict] = {}
        self._pending: deque[str] = deque()
        self._cancel: dict[str, threading.Event] = {}
        self._stopping = False
        self._thread: threading.Thread | None = None
        self._load()

    def _load(self) -> None:
        for path in self.jobs_dir.glob("*/job.json"):
            job = json.loads(path.read_text(encoding="utf-8"))
            if job["status"] not in TERMINAL:
                job.update(status="failed", error={"code": 1, "stage": job.get("stage"), "message": "server stopped before the job finished"})
            self._jobs[job["id"]] = job
            self._save(job)

    def _save(self, job: dict) -> None:
        path = self.jobs_dir / job["id"] / "job.json"
        temporary = path.with_suffix(".tmp")
        temporary.write_text(json.dumps(job, ensure_ascii=False), encoding="utf-8")
        os.replace(temporary, path)

    def new_job_dir(self) -> tuple[str, Path]:
        job_id = uuid.uuid4().hex
        job_dir = self.jobs_dir / job_id
        job_dir.mkdir()
        return job_id, job_dir

    def submit(self, job_id: str, source: Path, params: JobParams) -> dict:
        job = {"id": job_id, "status": "queued", "stage": None, "stages": [], "artifacts": [], "error": None, "params": asdict(params), "input": source.name, "mode": "full", "revision": 0, "timing": None}
        with self._condition:
            self._jobs[job_id] = job
            self._cancel[job_id] = threading.Event()
            self._save(job)
            self._pending.append(job_id)
            self._condition.notify()
            return copy.deepcopy(job)

    def reprocess(self, job_id: str, changes: dict) -> dict | None:
        """Queue the same job again, rebuilding only from its raw MIDI."""
        with self._condition:
            job = self._jobs.get(job_id)
            if job is None:
                return None
            if job["status"] not in TERMINAL:
                raise ReprocessError("job is still queued or running")
            manifest = read_manifest(self.jobs_dir / job_id)
            if not manifest or "source" not in manifest:
                raise ReprocessError("job has no raw MIDI to reprocess")
            available = [item["stem"] for item in manifest["source"]["stems"]]
            stems = changes.get("stems") or [item["stem"] for item in manifest["stems"]]
            if not set(stems) <= set(available):
                raise ReprocessError(f"only transcribed stems can be reprocessed: {', '.join(available)}")
            job.update(status="queued", mode="reprocess", stage=None, stages=[], error=None)
            job["params"] = {**job["params"], **changes, "stems": list(stems)}
            self._cancel[job_id] = threading.Event()
            self._save(job)
            self._pending.append(job_id)
            self._condition.notify()
            return copy.deepcopy(job)

    def get(self, job_id: str) -> dict | None:
        with self._condition:
            job = self._jobs.get(job_id)
            return copy.deepcopy(job) if job else None

    def cancel(self, job_id: str) -> dict | None:
        with self._condition:
            job = self._jobs.get(job_id)
            if job is None:
                return None
            if job["status"] not in TERMINAL:
                self._cancel[job_id].set()
                if job_id in self._pending:
                    self._pending.remove(job_id)
                    job["status"] = "cancelled"
                else:
                    job["status"] = "cancelling"
                self._save(job)
            return copy.deepcopy(job)

    def _update(self, job_id: str, changes: dict) -> None:
        with self._condition:
            job = self._jobs[job_id]
            job.update(copy.deepcopy(changes))
            self._save(job)

    def _run(self, job_id: str) -> None:
        job = self.get(job_id)
        assert job is not None
        job_dir = self.jobs_dir / job_id
        context = RunContext(job_dir, self.work_dir, self._cancel[job_id], lambda changes: self._update(job_id, changes))
        params = JobParams(**{**job["params"], "stems": tuple(job["params"]["stems"])})
        try:
            if job.get("mode") == "reprocess":
                artifacts = reprocess_pipeline(context, params)
            else:
                artifacts = run_pipeline(context, job_dir / job["input"], params)
            self._update(job_id, {"status": "succeeded", "stage": None, "artifacts": artifacts, "revision": job.get("revision", 0) + 1})
        except StageError as error:
            status = "cancelled" if error.code == EXIT_CANCELLED else "failed"
            self._update(job_id, {"status": status, "error": {"code": error.code, "stage": error.stage, "message": str(error)}})
        except Exception as error:  # keep the queue alive on unexpected bugs
            self._update(job_id, {"status": "failed", "error": {"code": 1, "stage": None, "message": f"{type(error).__name__}: {error}"}})

    def _loop(self) -> None:
        while True:
            with self._condition:
                self._condition.wait_for(lambda: self._pending or self._stopping)
                if self._stopping:
                    return
                job_id = self._pending.popleft()
                self._jobs[job_id]["status"] = "running"
                self._save(self._jobs[job_id])
            self._run(job_id)
            try:
                prune(self.work_dir / "cache", self.cache_limit_bytes)
            except OSError as error:  # cleanup must never stall the queue
                print(f"cache cleanup failed: {error}", file=sys.stderr)

    def start(self) -> None:
        self._stopping = False
        self._thread = threading.Thread(target=self._loop, name="job-worker", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        with self._condition:
            self._stopping = True
            for event in self._cancel.values():
                event.set()
            self._condition.notify_all()
        if self._thread:
            self._thread.join(timeout=30)
