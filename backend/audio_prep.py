"""Deterministic FFmpeg audio preparation with a SHA-256 cache.

This module deliberately stores all outputs below the project work directory,
which is expected to live on the WSL ext4 filesystem, never under /mnt/c.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import signal
import subprocess
import sys
import tempfile
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Sequence


EXIT_INVALID_INPUT = 2
EXIT_FFMPEG_MISSING = 3
EXIT_FFMPEG_FAILED = 4
EXIT_DISK_GUARD = 5


class AudioPrepError(RuntimeError):
    """An expected audio preparation failure with a stable CLI exit code."""

    def __init__(self, code: int, message: str) -> None:
        super().__init__(message)
        self.code = code


@dataclass(frozen=True)
class PrepOptions:
    sample_rate: int = 44_100
    channels: int = 2
    trim_silence: bool = False
    silence_threshold_db: float = -50.0
    silence_duration_seconds: float = 0.25
    max_duration_seconds: float | None = None

    def validate(self) -> None:
        if self.sample_rate <= 0 or self.channels not in (1, 2):
            raise AudioPrepError(EXIT_INVALID_INPUT, "sample rate must be positive and channels must be 1 or 2")
        if self.silence_duration_seconds <= 0:
            raise AudioPrepError(EXIT_INVALID_INPUT, "silence duration must be positive")
        if self.max_duration_seconds is not None and self.max_duration_seconds <= 0:
            raise AudioPrepError(EXIT_INVALID_INPUT, "max duration must be positive")


def canonical_json(value: object) -> bytes:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def cache_key(source: Path, options: PrepOptions) -> str:
    digest = hashlib.sha256()
    digest.update(sha256_file(source).encode("ascii"))
    digest.update(b"\0audio_prep_v2\0")
    digest.update(canonical_json(asdict(options)))
    return digest.hexdigest()


def interrupt_on_sigterm() -> None:
    """Turn SIGTERM into KeyboardInterrupt so stage cleanup handlers run on job cancel."""

    def handler(signum: int, frame: object) -> None:
        raise KeyboardInterrupt

    signal.signal(signal.SIGTERM, handler)


def ensure_wsl_ext4(path: Path) -> None:
    """Reject the Windows mount used for large intermediate audio files."""
    resolved = path.resolve()
    if str(resolved).startswith("/mnt/c/") or resolved == Path("/mnt/c"):
        raise AudioPrepError(EXIT_INVALID_INPUT, "audio work/cache paths must be on WSL ext4, not /mnt/c")


def ensure_disk_space(path: Path, minimum_bytes: int) -> None:
    usage = shutil.disk_usage(path)
    if usage.free < minimum_bytes:
        required_mib = minimum_bytes / 1024 / 1024
        available_mib = usage.free / 1024 / 1024
        raise AudioPrepError(EXIT_DISK_GUARD, f"insufficient disk space at {path}: {available_mib:.0f} MiB free, {required_mib:.0f} MiB required")


def ffmpeg_command(source: Path, destination: Path, options: PrepOptions) -> list[str]:
    command = ["ffmpeg", "-nostdin", "-hide_banner", "-loglevel", "error", "-y", "-protocol_whitelist", "file,pipe", "-i", str(source)]
    if options.max_duration_seconds is not None:
        command.extend(["-t", str(options.max_duration_seconds)])
    if options.trim_silence:
        threshold = f"{options.silence_threshold_db}dB"
        duration = str(options.silence_duration_seconds)
        # Trim only leading/trailing silence. silenceremove's stop_* options would cut at the
        # first silent passage inside the music, so trim the reversed stream's start instead.
        trim = f"silenceremove=start_periods=1:start_duration={duration}:start_threshold={threshold}"
        command.extend(["-af", f"{trim},areverse,{trim},areverse"])
    command.extend(["-vn", "-ac", str(options.channels), "-ar", str(options.sample_rate), "-c:a", "pcm_s16le", str(destination)])
    return command


def prepare_audio(source: Path, cache_root: Path, options: PrepOptions, minimum_free_bytes: int = 2 * 1024**3) -> tuple[Path, bool, str]:
    source = source.resolve()
    cache_root = cache_root.resolve()
    options.validate()
    if not source.is_file():
        raise AudioPrepError(EXIT_INVALID_INPUT, f"input file does not exist: {source}")
    ensure_wsl_ext4(cache_root)
    cache_root.mkdir(parents=True, exist_ok=True)
    ensure_disk_space(cache_root, minimum_free_bytes)
    key = cache_key(source, options)
    output_dir = cache_root / key
    output_wav = output_dir / "audio.wav"
    metadata = output_dir / "metadata.json"
    if output_wav.is_file() and metadata.is_file():
        return output_wav, True, key

    if shutil.which("ffmpeg") is None:
        raise AudioPrepError(EXIT_FFMPEG_MISSING, "ffmpeg is not on PATH")

    temp_dir = Path(tempfile.mkdtemp(prefix=f".{key[:12]}-", dir=cache_root))
    temp_wav = temp_dir / "audio.wav"
    try:
        completed = subprocess.run(ffmpeg_command(source, temp_wav, options), capture_output=True, text=True, check=False)
        if completed.returncode != 0 or not temp_wav.is_file() or temp_wav.stat().st_size == 0:
            detail = (completed.stderr or completed.stdout or "unknown FFmpeg failure").strip()
            raise AudioPrepError(EXIT_FFMPEG_FAILED, f"ffmpeg failed ({completed.returncode}): {detail}")
        (temp_dir / "metadata.json").write_bytes(canonical_json({
            "cache_key": key,
            "input": str(source),
            "input_sha256": sha256_file(source),
            "options": asdict(options),
            "ffmpeg_command": ffmpeg_command(source, Path("audio.wav"), options),
        }))
        try:
            os.replace(temp_dir, output_dir)
        except FileExistsError:
            # Another local job finished the exact same deterministic artifact.
            shutil.rmtree(temp_dir, ignore_errors=True)
        if not output_wav.is_file():
            raise AudioPrepError(EXIT_FFMPEG_FAILED, "cache publish failed")
        return output_wav, False, key
    except BaseException:
        shutil.rmtree(temp_dir, ignore_errors=True)
        raise


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Decode local audio to deterministic 44.1 kHz PCM WAV.")
    parser.add_argument("input", type=Path)
    parser.add_argument("--cache-dir", type=Path, default=Path("work/cache/audio_prep"))
    parser.add_argument("--sample-rate", type=int, default=44_100)
    parser.add_argument("--channels", type=int, choices=(1, 2), default=2)
    parser.add_argument("--trim-silence", action="store_true")
    parser.add_argument("--silence-threshold-db", type=float, default=-50.0)
    parser.add_argument("--silence-duration", type=float, default=0.25)
    parser.add_argument("--max-duration", type=float)
    parser.add_argument("--min-free-gib", type=float, default=2.0)
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    interrupt_on_sigterm()
    args = parse_args(argv)
    options = PrepOptions(args.sample_rate, args.channels, args.trim_silence, args.silence_threshold_db, args.silence_duration, args.max_duration)
    try:
        output, cache_hit, key = prepare_audio(args.input, args.cache_dir, options, int(args.min_free_gib * 1024**3))
    except AudioPrepError as error:
        print(f"audio_prep error: {error}", file=sys.stderr)
        return error.code
    print(json.dumps({"output": str(output), "cache_hit": cache_hit, "cache_key": key}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
