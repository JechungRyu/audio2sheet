"""Offline, cached and process-isolated Demucs stem separation.

The parent process never loads a Demucs model. It starts ``demucs.separate`` in
a child process, publishes only requested stems atomically, and then exits with
CUDA allocations released. Model weights must be provisioned under the local
model repository before a production run; this module never downloads them.
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Sequence

import torch

from backend.audio_prep import canonical_json, ensure_disk_space, ensure_wsl_ext4, interrupt_on_sigterm, sha256_file


EXIT_INVALID_INPUT = 2
EXIT_DEVICE_UNAVAILABLE = 6
EXIT_MODEL_UNAVAILABLE = 7
EXIT_DEMUCS_FAILED = 8
EXIT_CUDA_OOM = 9
DEFAULT_STEMS = ("vocals", "drums", "bass", "other")


class SeparationError(RuntimeError):
    """Expected separation failure with a stable caller-visible error code."""

    def __init__(self, code: int, message: str) -> None:
        super().__init__(message)
        self.code = code


@dataclass(frozen=True)
class SeparationOptions:
    model: str = "htdemucs"
    segment_seconds: int = 7
    overlap: float = 0.15
    shifts: int = 0
    stems: tuple[str, ...] = DEFAULT_STEMS
    device: str = "auto"
    cpu_fallback_on_oom: bool = True

    def validate(self) -> None:
        if self.segment_seconds <= 0:
            raise SeparationError(EXIT_INVALID_INPUT, "segment duration must be positive")
        if not 0 <= self.overlap < 1:
            raise SeparationError(EXIT_INVALID_INPUT, "overlap must be >= 0 and < 1")
        if self.shifts < 0:
            raise SeparationError(EXIT_INVALID_INPUT, "shifts must be >= 0")
        if self.device not in {"auto", "cuda", "cpu"}:
            raise SeparationError(EXIT_INVALID_INPUT, "device must be auto, cuda, or cpu")
        if not self.stems or any(not stem.strip() for stem in self.stems):
            raise SeparationError(EXIT_INVALID_INPUT, "at least one non-empty stem is required")


def demucs_version() -> str:
    try:
        import demucs
        return str(getattr(demucs, "__version__", "unknown"))
    except ImportError as error:
        raise SeparationError(EXIT_DEMUCS_FAILED, "demucs is not installed in this environment") from error


def directory_hash(path: Path) -> str:
    """Hash local model files and their relative names deterministically."""
    digest = hashlib.sha256()
    for item in sorted(path.rglob("*")):
        if not item.is_file():
            continue
        digest.update(item.relative_to(path).as_posix().encode("utf-8"))
        digest.update(b"\0")
        digest.update(sha256_file(item).encode("ascii"))
        digest.update(b"\0")
    return digest.hexdigest()


def model_hash(model: str, model_repo: Path) -> str:
    if model == "demucs_unittest":
        return "builtin-demucs-unittest"
    if not model_repo.is_dir():
        raise SeparationError(EXIT_MODEL_UNAVAILABLE, f"offline Demucs model repository is missing: {model_repo}")
    fingerprint = directory_hash(model_repo)
    if fingerprint == hashlib.sha256(b"").hexdigest():
        raise SeparationError(EXIT_MODEL_UNAVAILABLE, f"offline Demucs model repository is empty: {model_repo}")
    return fingerprint


def separation_cache_key(source: Path, options: SeparationOptions, weights_hash: str) -> str:
    payload = {
        "schema": "demucs_separation_v1",
        "audio_sha256": sha256_file(source),
        "demucs_version": demucs_version(),
        "model": options.model,
        "model_hash": weights_hash,
        "segment_seconds": options.segment_seconds,
        "overlap": options.overlap,
        "shifts": options.shifts,
        "stems": list(options.stems),
    }
    return hashlib.sha256(canonical_json(payload)).hexdigest()


def choose_device(requested: str) -> str:
    if requested == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"
    if requested == "cuda" and not torch.cuda.is_available():
        raise SeparationError(EXIT_DEVICE_UNAVAILABLE, "CUDA was requested but is unavailable")
    return requested


def release_cuda() -> None:
    """Run even though model inference is isolated in a subprocess."""
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def is_cuda_oom(text: str) -> bool:
    lowered = text.lower()
    return "cuda out of memory" in lowered or "out of memory" in lowered and "cuda" in lowered


def worker_command(source: Path, staging: Path, options: SeparationOptions, model_repo: Path, device: str) -> list[str]:
    command = [
        sys.executable, "-m", "demucs.separate",
        "--name", options.model,
        "--device", device,
        "--segment", str(options.segment_seconds),
        "--overlap", str(options.overlap),
        "--shifts", str(options.shifts),
        "--out", str(staging / "worker_output"),
        "--filename", "{stem}.wav",
    ]
    if options.model != "demucs_unittest":
        command.extend(["--repo", str(model_repo)])
    command.append(str(source))
    return command


def invoke_worker(source: Path, staging: Path, options: SeparationOptions, model_repo: Path, device: str) -> subprocess.CompletedProcess[str]:
    # Demucs does not need Internet access when --repo points to a provisioned local model repository.
    environment = os.environ.copy()
    environment.update({"HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1"})
    return subprocess.run(worker_command(source, staging, options, model_repo, device), text=True, capture_output=True, check=False, env=environment)


def collect_stems(staging: Path, model: str, stems: tuple[str, ...]) -> dict[str, Path]:
    model_folder = model.replace("hf://", "").replace("/", "_")
    output_root = staging / "worker_output" / model_folder
    result: dict[str, Path] = {}
    for stem in stems:
        candidate = output_root / f"{stem}.wav"
        if not candidate.is_file() or candidate.stat().st_size == 0:
            raise SeparationError(EXIT_DEMUCS_FAILED, f"Demucs did not produce requested stem: {stem}")
        result[stem] = candidate
    return result


def separate_audio(source: Path, cache_root: Path, model_repo: Path, options: SeparationOptions, minimum_free_bytes: int = 4 * 1024**3) -> tuple[Path, bool, str, str]:
    source = source.resolve()
    cache_root = cache_root.resolve()
    model_repo = model_repo.resolve()
    options.validate()
    if not source.is_file():
        raise SeparationError(EXIT_INVALID_INPUT, f"input file does not exist: {source}")
    ensure_wsl_ext4(cache_root)
    cache_root.mkdir(parents=True, exist_ok=True)
    ensure_disk_space(cache_root, minimum_free_bytes)
    weights_hash = model_hash(options.model, model_repo)
    key = separation_cache_key(source, options, weights_hash)
    target = cache_root / key
    manifest = target / "metadata.json"
    if manifest.is_file() and all((target / "stems" / f"{stem}.wav").is_file() for stem in options.stems):
        return target, True, key, json.loads(manifest.read_text(encoding="utf-8"))["device_used"]

    device = choose_device(options.device)
    staging = Path(tempfile.mkdtemp(prefix=f".{key[:12]}-", dir=cache_root))
    try:
        release_cuda()
        completed = invoke_worker(source, staging, options, model_repo, device)
        log = f"{completed.stdout}\n{completed.stderr}".strip()
        fallback_reason: str | None = None
        if completed.returncode != 0 and device == "cuda" and options.cpu_fallback_on_oom and is_cuda_oom(log):
            fallback_reason = "cuda_oom"
            shutil.rmtree(staging / "worker_output", ignore_errors=True)
            release_cuda()
            device = "cpu"
            completed = invoke_worker(source, staging, options, model_repo, device)
            log = f"{completed.stdout}\n{completed.stderr}".strip()
        if completed.returncode != 0:
            code = EXIT_CUDA_OOM if is_cuda_oom(log) else EXIT_DEMUCS_FAILED
            raise SeparationError(code, f"Demucs worker failed ({completed.returncode}): {log[-2000:]}")
        outputs = collect_stems(staging, options.model, options.stems)
        stems_dir = staging / "stems"
        stems_dir.mkdir()
        for stem, source_stem in outputs.items():
            shutil.copy2(source_stem, stems_dir / f"{stem}.wav")
        # Keep only explicitly requested stems; the worker output can be several GB.
        shutil.rmtree(staging / "worker_output", ignore_errors=True)
        metadata = {
            "cache_key": key,
            "input": str(source),
            "input_sha256": sha256_file(source),
            "demucs_version": demucs_version(),
            "model": options.model,
            "model_hash": weights_hash,
            "options": asdict(options),
            "device_used": device,
            "fallback_reason": fallback_reason,
            "stems": list(options.stems),
        }
        (staging / "metadata.json").write_bytes(canonical_json(metadata))
        try:
            os.replace(staging, target)
        except FileExistsError:
            shutil.rmtree(staging, ignore_errors=True)
        if not manifest.is_file():
            raise SeparationError(EXIT_DEMUCS_FAILED, "cache publish failed")
        return target, False, key, device
    except BaseException:
        shutil.rmtree(staging, ignore_errors=True)
        raise
    finally:
        release_cuda()


def parse_stems(value: str) -> tuple[str, ...]:
    stems = tuple(stem.strip() for stem in value.split(",") if stem.strip())
    if len(set(stems)) != len(stems):
        raise argparse.ArgumentTypeError("stems must not contain duplicates")
    return stems


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Separate audio with offline, cached, subprocess-isolated Demucs.")
    parser.add_argument("input", type=Path)
    parser.add_argument("--cache-dir", type=Path, default=Path("work/cache/separation"))
    parser.add_argument("--model-repo", type=Path, default=Path("work/models/demucs"))
    parser.add_argument("--model", default="htdemucs")
    parser.add_argument("--segment", type=int, default=7)
    parser.add_argument("--overlap", type=float, default=0.15)
    parser.add_argument("--shifts", type=int, default=0)
    parser.add_argument("--stems", type=parse_stems, default=DEFAULT_STEMS)
    parser.add_argument("--device", choices=("auto", "cuda", "cpu"), default="auto")
    parser.add_argument("--no-cpu-fallback-on-oom", action="store_true")
    parser.add_argument("--min-free-gib", type=float, default=4.0)
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    interrupt_on_sigterm()
    args = parse_args(argv)
    options = SeparationOptions(args.model, args.segment, args.overlap, args.shifts, args.stems, args.device, not args.no_cpu_fallback_on_oom)
    try:
        output, cache_hit, key, device = separate_audio(args.input, args.cache_dir, args.model_repo, options, int(args.min_free_gib * 1024**3))
    except SeparationError as error:
        print(f"separate error: {error}", file=sys.stderr)
        return error.code
    print(json.dumps({"output": str(output), "cache_hit": cache_hit, "cache_key": key, "device_used": device}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
