"""Loopback-only HTTP bridge between the Windows browser and the WSL2 pipeline."""
from __future__ import annotations

import argparse
import re
import shutil
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Literal

from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from starlette.middleware.trustedhost import TrustedHostMiddleware

from backend.audio_prep import ensure_wsl_ext4
from backend.cache_cleanup import DEFAULT_LIMIT_BYTES
from backend.queue import JobQueue, ReprocessError
from backend.runner import PROJECT_ROOT, JobParams

HOST = "127.0.0.1"
ORIGIN_PATTERN = r"http://(127\.0\.0\.1|localhost)(:\d+)?"
AUDIO_SUFFIXES = {".wav", ".mp3", ".flac", ".m4a", ".ogg", ".aac"}
STEMS = ("vocals", "drums", "bass", "other")
MAX_UPLOAD_BYTES = 200 * 1024**2
VIEWER_DIR = PROJECT_ROOT / "viewer"
# Enforces the offline rule in the browser: the viewer can only talk to this server.
CONTENT_SECURITY_POLICY = (
    "default-src 'self'; script-src 'self' blob:; worker-src 'self' blob:; style-src 'self' 'unsafe-inline'; "
    "font-src 'self' data:; img-src 'self' data: blob:; media-src 'self' blob:; connect-src 'self' blob: data:"
)


def save_upload(upload: UploadFile, destination: Path, limit: int) -> None:
    size = 0
    with destination.open("wb") as target:
        while block := upload.file.read(1024 * 1024):
            size += len(block)
            if size > limit:
                raise HTTPException(413, "upload is too large")
            target.write(block)
    if size == 0:
        raise HTTPException(422, "upload is empty")


def parse_stem_list(stems: str) -> list[str]:
    selected = [item.strip() for item in stems.split(",") if item.strip()]
    if not selected or len(set(selected)) != len(selected) or not set(selected) <= set(STEMS):
        raise HTTPException(422, f"stems must be unique values from {', '.join(STEMS)}")
    return selected


def check_multiplier(value: float) -> None:
    if value not in (0.5, 1.0, 2.0):
        raise HTTPException(422, "tempo_multiplier must be 0.5, 1, or 2")


def create_app(work_dir: Path = PROJECT_ROOT / "work", start_worker: bool = True, max_upload_bytes: int = MAX_UPLOAD_BYTES,
               cache_limit_bytes: int = DEFAULT_LIMIT_BYTES) -> FastAPI:
    ensure_wsl_ext4(work_dir)
    jobs = JobQueue(work_dir, cache_limit_bytes)

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        if start_worker:
            jobs.start()
        yield
        jobs.stop()

    # docs_url/redoc_url load scripts from a CDN, which the offline rule forbids.
    app = FastAPI(title="audio2sheet", lifespan=lifespan, docs_url=None, redoc_url=None)
    app.state.jobs = jobs

    @app.middleware("http")
    async def reject_foreign_origins(request: Request, call_next):
        # CORS alone does not stop a remote web page from POSTing a form to localhost.
        origin = request.headers.get("origin")
        if origin and not re.fullmatch(ORIGIN_PATTERN, origin):
            return JSONResponse({"detail": "origin not allowed"}, status_code=403)
        response = await call_next(request)
        response.headers["content-security-policy"] = CONTENT_SECURITY_POLICY
        # Reprocessing replaces artifacts in place, and viewer files change between versions.
        response.headers.setdefault("cache-control", "no-cache")
        return response

    app.add_middleware(CORSMiddleware, allow_origin_regex=ORIGIN_PATTERN, allow_methods=["GET", "POST"], allow_headers=["*"])
    app.add_middleware(TrustedHostMiddleware, allowed_hosts=["127.0.0.1", "localhost"])

    def require(job: dict | None) -> dict:
        if job is None:
            raise HTTPException(404, "job not found")
        return job

    @app.get("/health")
    def health() -> dict:
        return {"status": "ok"}

    @app.post("/jobs", status_code=202)
    def create_job(
        file: UploadFile = File(...),
        stems: str = Form("vocals,bass,other"),
        engine: Literal["auto", "basic_pitch", "transkun", "muscriptor", "yourmt3"] = Form("auto"),
        device: Literal["auto", "cuda", "cpu"] = Form("auto"),
        trim_silence: bool = Form(False),
        max_duration: float | None = Form(None, gt=0),
        onset_threshold: float = Form(0.5, ge=0, le=1),
        frame_threshold: float = Form(0.3, ge=0, le=1),
        tempo: float | None = Form(None, ge=20, le=400),
        tempo_multiplier: float = Form(1.0),
        first_downbeat: float | None = Form(None, ge=0),
        minimum_note_ms: float = Form(80.0, ge=0),
        minimum_velocity: int = Form(20, ge=0, le=127),
        grid: Literal["off", "1/8", "1/16", "triplet"] = Form("off"),
        remove_bass_octaves: bool = Form(True),
    ) -> dict:
        selected = tuple(parse_stem_list(stems))
        check_multiplier(tempo_multiplier)
        suffix = Path(file.filename or "").suffix.lower()
        if suffix not in AUDIO_SUFFIXES:
            raise HTTPException(415, f"supported formats: {', '.join(sorted(AUDIO_SUFFIXES))}")
        job_id, job_dir = jobs.new_job_dir()
        source = job_dir / f"input{suffix}"
        try:
            save_upload(file, source, max_upload_bytes)
        except BaseException:
            shutil.rmtree(job_dir, ignore_errors=True)
            raise
        params = JobParams(selected, engine, device, trim_silence, max_duration, onset_threshold, frame_threshold, tempo, tempo_multiplier, first_downbeat, minimum_note_ms, minimum_velocity, grid, remove_bass_octaves)
        return jobs.submit(job_id, source, params)

    @app.post("/jobs/{job_id}/reprocess", status_code=202)
    def reprocess_job(
        job_id: str,
        stems: str | None = Form(None),
        tempo: float | None = Form(None, ge=20, le=400),
        tempo_multiplier: float = Form(1.0),
        first_downbeat: float | None = Form(None, ge=0),
        minimum_note_ms: float = Form(80.0, ge=0),
        minimum_velocity: int = Form(20, ge=0, le=127),
        grid: Literal["off", "1/8", "1/16", "triplet"] = Form("off"),
        remove_bass_octaves: bool = Form(True),
    ) -> dict:
        """Omitted fields take their defaults, except stems, which keeps the current ones."""
        check_multiplier(tempo_multiplier)
        changes = {"tempo": tempo, "tempo_multiplier": tempo_multiplier, "first_downbeat": first_downbeat,
                   "minimum_note_ms": minimum_note_ms, "minimum_velocity": minimum_velocity, "grid": grid,
                   "remove_bass_octaves": remove_bass_octaves}
        if stems is not None:
            changes["stems"] = parse_stem_list(stems)
        try:
            return require(jobs.reprocess(job_id, changes))
        except ReprocessError as error:
            raise HTTPException(409, str(error)) from error

    @app.get("/jobs/{job_id}")
    def get_job(job_id: str) -> dict:
        return require(jobs.get(job_id))

    @app.post("/jobs/{job_id}/cancel")
    def cancel_job(job_id: str) -> dict:
        return require(jobs.cancel(job_id))

    @app.get("/jobs/{job_id}/artifacts/{name}")
    def get_artifact(job_id: str, name: str) -> FileResponse:
        job = require(jobs.get(job_id))
        if name not in job["artifacts"]:  # whitelist, so no path traversal
            raise HTTPException(404, "artifact not found")
        return FileResponse(jobs.jobs_dir / job_id / "artifacts" / name, filename=name)

    if VIEWER_DIR.is_dir():
        app.mount("/", StaticFiles(directory=VIEWER_DIR, html=True), name="viewer")  # must stay last
    return app


def main() -> int:
    import uvicorn

    parser = argparse.ArgumentParser(description="Serve the audio2sheet API on 127.0.0.1 only.")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--work-dir", type=Path, default=PROJECT_ROOT / "work")
    parser.add_argument("--cache-limit-gib", type=float, default=DEFAULT_LIMIT_BYTES / 1024**3,
                        help="least recently used cache entries are deleted above this size")
    args = parser.parse_args()
    uvicorn.run(create_app(args.work_dir, cache_limit_bytes=int(args.cache_limit_gib * 1024**3)), host=HOST, port=args.port)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
