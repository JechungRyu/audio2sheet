"""Run one job's pipeline stages as guarded subprocesses.

Each stage is a separate process, so Demucs and the transcription model can never
be resident on the GPU together. This module must not import torch or TensorFlow.
"""
from __future__ import annotations

import json
import os
import shutil
import signal
import subprocess
import sys
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

import psutil

PROJECT_ROOT = Path(__file__).resolve().parent.parent
STAGE_TIMEOUTS = {"audio_prep": 600, "separate": 1800, "tempo": 600, "transcribe": 1800, "postprocess": 300, "export": 600}
EXIT_TIMEOUT = 20
EXIT_MEMORY_GUARD = 21
EXIT_CANCELLED = 22


class StageError(RuntimeError):
    def __init__(self, stage: str, code: int, message: str) -> None:
        super().__init__(message)
        self.stage = stage
        self.code = code


@dataclass(frozen=True)
class JobParams:
    stems: tuple[str, ...] = ("vocals", "bass", "other")
    engine: str = "auto"
    device: str = "auto"
    trim_silence: bool = False
    max_duration: float | None = None
    onset_threshold: float = 0.5
    frame_threshold: float = 0.3
    tempo: float | None = None  # None = estimate from the audio
    tempo_multiplier: float = 1.0
    first_downbeat: float | None = None
    minimum_note_ms: float = 80.0
    minimum_velocity: int = 20
    grid: str = "off"
    remove_bass_octaves: bool = True


@dataclass
class RunContext:
    job_dir: Path
    work_dir: Path
    cancel: threading.Event
    on_update: Callable[[dict], None]
    max_rss_bytes: int = 7 * 1024**3
    stages: list[dict] = field(default_factory=list)


def gpu_used_mib() -> int | None:
    if shutil.which("nvidia-smi") is None:
        return None
    try:
        result = subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"], text=True, capture_output=True, check=False, timeout=10)
        return max(int(line) for line in result.stdout.split()) if result.returncode == 0 else None
    except (ValueError, subprocess.TimeoutExpired):
        return None


def tree_rss(pid: int) -> int:
    total = 0
    try:
        root = psutil.Process(pid)
        for process in [root, *root.children(recursive=True)]:
            try:
                total += process.memory_info().rss
            except psutil.Error:
                pass
    except psutil.Error:
        pass
    return total


def stop_group(process: subprocess.Popen, grace_seconds: float = 10.0) -> None:
    """SIGTERM lets the stage delete partial output; SIGKILL is the backstop."""
    try:
        os.killpg(process.pid, signal.SIGTERM)
        process.wait(timeout=grace_seconds)
    except ProcessLookupError:
        pass
    except subprocess.TimeoutExpired:
        pass
    try:
        os.killpg(process.pid, signal.SIGKILL)  # also reaps stray grandchildren
    except ProcessLookupError:
        pass
    process.wait()


def staging_dirs(cache_dir: Path) -> set[Path]:
    return {path for path in cache_dir.glob(".*") if path.is_dir()} if cache_dir.is_dir() else set()


def run_stage(context: RunContext, stage: str, command: list[str], cache_dir: Path, timeout: float | None = None) -> dict:
    """Run a stage CLI and return the JSON object on its last stdout line."""
    if context.cancel.is_set():
        raise StageError(stage, EXIT_CANCELLED, "cancelled")
    timeout = STAGE_TIMEOUTS[stage] if timeout is None else timeout
    log_dir = context.job_dir / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    stdout_path, stderr_path = log_dir / f"{stage}.out.log", log_dir / f"{stage}.err.log"
    record = {"stage": stage, "status": "running", "peak_rss_bytes": 0, "peak_gpu_memory_mib": None}
    context.stages.append(record)
    context.on_update({"stage": stage, "stages": context.stages})
    stale = staging_dirs(cache_dir)
    started = time.monotonic()
    failure: tuple[int, str] | None = None
    # Logs are appended because postprocess runs once per stem.
    with stdout_path.open("ab") as stdout, stderr_path.open("ab") as stderr:
        process = subprocess.Popen(command, cwd=PROJECT_ROOT, stdout=stdout, stderr=stderr, start_new_session=True)
        try:
            next_gpu_sample = 0.0
            while process.poll() is None:
                now = time.monotonic()
                record["peak_rss_bytes"] = max(record["peak_rss_bytes"], tree_rss(process.pid))
                if now >= next_gpu_sample:
                    used = gpu_used_mib()
                    if used is not None:
                        record["peak_gpu_memory_mib"] = max(record["peak_gpu_memory_mib"] or 0, used)
                    next_gpu_sample = now + 1.0
                if context.cancel.is_set():
                    failure = (EXIT_CANCELLED, "cancelled")
                elif now - started > timeout:
                    failure = (EXIT_TIMEOUT, f"stage exceeded {timeout:.0f}s timeout")
                elif record["peak_rss_bytes"] > context.max_rss_bytes:
                    failure = (EXIT_MEMORY_GUARD, f"stage exceeded {context.max_rss_bytes} bytes RSS")
                if failure:
                    break
                context.cancel.wait(0.2)
        finally:
            if process.poll() is None:
                stop_group(process)
    record["elapsed_seconds"] = round(time.monotonic() - started, 3)
    if failure is None and process.returncode != 0:
        detail = stderr_path.read_text(encoding="utf-8", errors="replace").strip()[-2000:]
        failure = (process.returncode, detail or f"exit code {process.returncode}")
    if failure:
        for leftover in staging_dirs(cache_dir) - stale:
            shutil.rmtree(leftover, ignore_errors=True)
        record["status"] = "cancelled" if failure[0] == EXIT_CANCELLED else "failed"
        context.on_update({"stages": context.stages})
        raise StageError(stage, *failure)
    lines = stdout_path.read_text(encoding="utf-8", errors="replace").strip().splitlines()
    try:
        result = json.loads(lines[-1])
    except (IndexError, json.JSONDecodeError) as error:
        record["status"] = "failed"
        raise StageError(stage, 1, "stage produced no JSON result") from error
    mark_used(cache_dir, result)
    record["status"] = "done"
    record["cache_hit"] = result.get("cache_hit", all(a.get("cache_hit") for a in result.get("artifacts", [{}])))
    context.on_update({"stages": context.stages})
    return result


def mark_used(cache_dir: Path, result: dict) -> None:
    """Refresh the mtime of the cache entries a stage used; cleanup evicts the oldest."""
    for item in (result, *result.get("artifacts", [])):
        key = item.get("cache_key")
        if key and (cache_dir / key).is_dir():
            os.utime(cache_dir / key)


def module_command(module: str, *arguments: object) -> list[str]:
    return [sys.executable, "-m", f"backend.{module}", *map(str, arguments)]


def publish(source: Path, artifacts_dir: Path, name: str) -> None:
    """Atomically put a cache file into the job, so a download never sees half a file."""
    temporary = artifacts_dir / f".{name}.tmp"
    temporary.unlink(missing_ok=True)
    try:
        os.link(source, temporary)  # cache files are never rewritten in place
    except OSError:
        shutil.copy2(source, temporary)
    os.replace(temporary, artifacts_dir / name)


def read_manifest(job_dir: Path) -> dict | None:
    path = job_dir / "artifacts" / "manifest.json"
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else None


def run_pipeline(context: RunContext, source: Path, params: JobParams) -> list[str]:
    cache = context.work_dir / "cache"

    prep_args = [source, "--cache-dir", cache / "audio_prep"]
    if params.trim_silence:
        prep_args.append("--trim-silence")
    if params.max_duration is not None:
        prep_args += ["--max-duration", params.max_duration]
    prepared = run_stage(context, "audio_prep", module_command("audio_prep", *prep_args), cache / "audio_prep")

    # All four stems are always separated so changing the selection reuses the cache.
    separated = run_stage(context, "separate", module_command(
        "separate", prepared["output"], "--cache-dir", cache / "separation",
        "--model-repo", context.work_dir / "models" / "demucs", "--device", params.device), cache / "separation")

    transcribed = run_stage(context, "transcribe", module_command(
        "transcribe", separated["output"], "--cache-dir", cache / "transcription", "--stems", ",".join(params.stems),
        "--engine", params.engine, "--device", params.device, "--onset-threshold", params.onset_threshold,
        "--frame-threshold", params.frame_threshold), cache / "transcription")

    return render_score(context, params, Path(separated["output"]), transcribed["artifacts"], Path(prepared["output"]))


def reprocess_pipeline(context: RunContext, params: JobParams) -> list[str]:
    """Rebuild the score from the job's raw MIDI, without Demucs or transcription."""
    manifest = read_manifest(context.job_dir)
    if not manifest or "source" not in manifest:
        raise StageError("tempo", 2, "job has no raw MIDI to reprocess")
    artifacts = context.job_dir / "artifacts"
    return render_score(context, params, Path(manifest["source"]["separation_dir"]), manifest["source"]["stems"], artifacts / "audio.wav")


def render_score(context: RunContext, params: JobParams, separation_dir: Path, transcribed: list[dict], audio: Path) -> list[str]:
    """tempo -> postprocess -> export. Artifacts are replaced only if every stage succeeds."""
    cache = context.work_dir / "cache"
    artifacts = context.job_dir / "artifacts"
    artifacts.mkdir(parents=True, exist_ok=True)

    tempo_args: list[object] = [separation_dir, "--cache-dir", cache / "tempo", "--multiplier", params.tempo_multiplier]
    if params.tempo is not None:
        tempo_args += ["--tempo", params.tempo]
    # The job keeps its own copy of the beat analysis, so reprocessing does not need the stems.
    saved_analysis = artifacts / "tempo_analysis.json"
    if saved_analysis.is_file():
        tempo_args += ["--analysis", saved_analysis]
    timing = run_stage(context, "tempo", module_command("tempo", *tempo_args), cache / "tempo")
    tempo = timing["tempo"]
    anchor = timing["beat_anchor"] if params.first_downbeat is None else params.first_downbeat
    timing_info = {key: timing[key] for key in ("tempo", "source", "steady")} | {"beat_anchor": anchor}

    outputs: dict[str, Path] = {"audio.wav": audio}
    if timing["cache_key"]:
        outputs["tempo_analysis.json"] = cache / "tempo" / timing["cache_key"] / "metadata.json"
    else:
        outputs["tempo_analysis.json"] = saved_analysis
    parts: list[str] = []
    stems: list[dict] = []
    for item in transcribed:
        if item["stem"] not in params.stems:
            continue
        # Prefer the job's own copy of the raw MIDI, which survives cache cleanup.
        stored = artifacts / Path(item["raw_midi"]).name
        raw = stored if stored.is_file() else Path(item["raw_midi"])
        cleaned = run_stage(context, "postprocess", module_command(
            "postprocess", raw, "--cache-dir", cache / "postprocess", "--minimum-note-ms", params.minimum_note_ms,
            "--minimum-velocity", params.minimum_velocity, "--grid", params.grid,
            "--tempo", tempo, "--beat-anchor", anchor,
            *(["--remove-octave-overlaps"] if params.remove_bass_octaves and item["stem"] == "bass" else [])), cache / "postprocess")
        clean = Path(cleaned["output"])
        outputs[raw.name], outputs[clean.name] = raw, clean
        parts.append(f"{item['stem']}={clean}")
        stems.append(item)

    exported = run_stage(context, "export", module_command(
        "export_score", *parts, "--cache-dir", cache / "export", "--tempo", tempo, "--beat-anchor", anchor), cache / "export")
    output = Path(exported["output"])
    outputs["score.musicxml"], outputs["score.mid"] = output / "score.musicxml", output / "score.mid"
    origin = json.loads((output / "metadata.json").read_text(encoding="utf-8"))["score_origin_seconds"]

    manifest = {
        "primary": {"musicxml": "score.musicxml", "midi": "score.mid", "audio": "audio.wav"},
        "timing": timing_info | {"score_origin_seconds": origin},
        "stems": stems,
        # Everything transcribed stays listed, so a dropped stem can be brought back.
        "source": {"separation_dir": str(separation_dir), "stems": transcribed},
    }
    staged = context.job_dir / "manifest.json"
    staged.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    for name, path in outputs.items():
        if path != artifacts / name:
            publish(path, artifacts, name)
    os.replace(staged, artifacts / "manifest.json")
    context.on_update({"timing": manifest["timing"]})
    return [*outputs, "manifest.json"]
