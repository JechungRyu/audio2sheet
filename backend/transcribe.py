"""Process-isolated, pluggable stem-to-MIDI transcription.

Only one engine worker is alive at a time. This prevents Demucs and TensorFlow
or PyTorch transcription models from sharing the GTX 1650's 4 GB VRAM.
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import importlib.metadata
import importlib.util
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
EXIT_ENGINE_UNAVAILABLE = 10
EXIT_ENGINE_FAILED = 11
EXIT_CUDA_OOM = 12
DEFAULT_STEMS = ("vocals", "drums", "bass", "other")
PIANO_STEMS = {"piano", "keys", "keyboard"}
# Filled by tools/setup_tf_gpu.sh.
TF_CUDA_DIR = Path(__file__).resolve().parent.parent / "vendor" / "tf-cuda"


class TranscriptionError(RuntimeError):
    def __init__(self, code: int, message: str) -> None:
        super().__init__(message)
        self.code = code


@dataclass(frozen=True)
class TranscriptionOptions:
    engine: str = "auto"
    device: str = "auto"
    onset_threshold: float = 0.5
    frame_threshold: float = 0.3
    minimum_note_ms: float = 127.7
    minimum_frequency: float | None = None
    maximum_frequency: float | None = None
    tempo: float = 120.0

    def validate(self) -> None:
        if self.engine not in {"auto", "basic_pitch", "transkun", "muscriptor", "yourmt3"}:
            raise TranscriptionError(EXIT_INVALID_INPUT, "unknown transcription engine")
        if self.device not in {"auto", "cuda", "cpu"}:
            raise TranscriptionError(EXIT_INVALID_INPUT, "device must be auto, cuda, or cpu")
        if not 0 <= self.onset_threshold <= 1 or not 0 <= self.frame_threshold <= 1:
            raise TranscriptionError(EXIT_INVALID_INPUT, "onset and frame thresholds must be in [0, 1]")
        if self.minimum_note_ms <= 0 or self.tempo <= 0:
            raise TranscriptionError(EXIT_INVALID_INPUT, "minimum note length and tempo must be positive")
        if self.minimum_frequency is not None and self.minimum_frequency <= 0:
            raise TranscriptionError(EXIT_INVALID_INPUT, "minimum frequency must be positive")
        if self.maximum_frequency is not None and self.maximum_frequency <= 0:
            raise TranscriptionError(EXIT_INVALID_INPUT, "maximum frequency must be positive")
        if self.minimum_frequency and self.maximum_frequency and self.minimum_frequency >= self.maximum_frequency:
            raise TranscriptionError(EXIT_INVALID_INPUT, "minimum frequency must be lower than maximum frequency")


def package_version(name: str) -> str:
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return "not-installed"


def hash_path(path: Path) -> str:
    digest = hashlib.sha256()
    if path.is_file():
        return sha256_file(path)
    if path.is_dir():
        for item in sorted(path.rglob("*")):
            if item.is_file():
                digest.update(item.relative_to(path).as_posix().encode())
                digest.update(sha256_file(item).encode())
        return digest.hexdigest()
    return "not-found"


def engine_version_and_model_hash(engine: str) -> tuple[str, str]:
    if engine == "basic_pitch":
        # Do not import basic_pitch here: importing it initializes TensorFlow in
        # the parent/cache-hit process and could reserve GPU memory.
        spec = importlib.util.find_spec("basic_pitch")
        if spec is None or not spec.submodule_search_locations:
            raise TranscriptionError(EXIT_ENGINE_UNAVAILABLE, "basic-pitch is not installed")
        model_path = Path(next(iter(spec.submodule_search_locations))) / "saved_models" / "icassp_2022" / "nmp"
        return package_version("basic-pitch"), hash_path(model_path)
    if engine == "transkun":
        if shutil.which("transkun") is None:
            raise TranscriptionError(EXIT_ENGINE_UNAVAILABLE, "transkun executable is not installed")
        return package_version("transkun"), "package-managed"
    if engine == "muscriptor":
        if shutil.which("muscriptor") is None:
            raise TranscriptionError(EXIT_ENGINE_UNAVAILABLE, "muscriptor executable is not installed")
        return package_version("muscriptor"), "package-managed"
    if engine == "yourmt3":
        raise TranscriptionError(EXIT_ENGINE_UNAVAILABLE, "YourMT3+ adapter is benchmark-only and not configured")
    raise TranscriptionError(EXIT_INVALID_INPUT, f"unknown engine: {engine}")


def choose_device(requested: str) -> str:
    if requested == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"
    if requested == "cuda" and not torch.cuda.is_available():
        raise TranscriptionError(EXIT_ENGINE_FAILED, "CUDA was requested but is unavailable")
    return requested


def release_cuda() -> None:
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def is_cuda_oom(text: str) -> bool:
    text = text.lower()
    return "cuda out of memory" in text or ("out of memory" in text and "cuda" in text)


def selected_engine(stem: str, requested: str) -> str:
    if requested != "auto":
        return requested
    return "transkun" if stem.lower() in PIANO_STEMS else "basic_pitch"


def transcription_cache_key(audio: Path, stem: str, engine: str, version: str, model_hash: str, options: TranscriptionOptions) -> str:
    payload = {
        "schema": "transcription_v1",
        "audio_sha256": sha256_file(audio),
        "stem_name": stem,
        "engine_name": engine,
        "engine_version": version,
        "model_hash": model_hash,
        "params": asdict(options),
    }
    return hashlib.sha256(canonical_json(payload)).hexdigest()


def worker_command(engine: str, audio: Path, output: Path, device: str, options: TranscriptionOptions) -> list[str]:
    command = [sys.executable, "-m", "backend.transcribe", "--_worker", "--engine", engine, "--device", device, "--worker-input", str(audio), "--worker-output", str(output)]
    for name, value in (("--onset-threshold", options.onset_threshold), ("--frame-threshold", options.frame_threshold), ("--minimum-note-ms", options.minimum_note_ms), ("--tempo", options.tempo)):
        command.extend([name, str(value)])
    if options.minimum_frequency is not None:
        command.extend(["--minimum-frequency", str(options.minimum_frequency)])
    if options.maximum_frequency is not None:
        command.extend(["--maximum-frequency", str(options.maximum_frequency)])
    return command


def add_tf_gpu_libraries(environment: dict[str, str], vendor: Path = TF_CUDA_DIR) -> None:
    """Point a TensorFlow worker at cuDNN 8, ptxas and libdevice. No-op if not set up."""
    cudnn = vendor / "nvidia" / "cudnn" / "lib"
    toolkit = vendor / "nvidia" / "cuda_nvcc"
    if not cudnn.is_dir() or not toolkit.is_dir():
        return
    spec = importlib.util.find_spec("nvidia")
    venv_libs = [
        str(library)
        for root in (spec.submodule_search_locations if spec else [])
        for library in sorted(Path(root).glob("*/lib"))
        if library.parent.name != "cudnn"  # that is PyTorch's cuDNN 9
    ]
    existing = environment.get("LD_LIBRARY_PATH")
    environment["LD_LIBRARY_PATH"] = os.pathsep.join([str(cudnn), *venv_libs, *([existing] if existing else [])])
    environment["PATH"] = os.pathsep.join([str(toolkit / "bin"), environment.get("PATH", "")])
    environment["XLA_FLAGS"] = f"{environment.get('XLA_FLAGS', '')} --xla_gpu_cuda_data_dir={toolkit}".strip()


def worker_environment(engine: str, device: str) -> dict[str, str]:
    environment = os.environ.copy()
    if device == "cpu":
        environment["CUDA_VISIBLE_DEVICES"] = "-1"
    elif engine == "basic_pitch":
        add_tf_gpu_libraries(environment)
    return environment


def run_worker(engine: str, audio: Path, output: Path, device: str, options: TranscriptionOptions) -> subprocess.CompletedProcess[str]:
    return subprocess.run(worker_command(engine, audio, output, device, options), text=True, capture_output=True, check=False, env=worker_environment(engine, device))


def transcribe_one(audio: Path, stem: str, cache_root: Path, options: TranscriptionOptions) -> dict[str, object]:
    audio = audio.resolve()
    if not audio.is_file():
        raise TranscriptionError(EXIT_INVALID_INPUT, f"stem does not exist: {audio}")
    initial_engine = selected_engine(stem, options.engine)
    candidates = [initial_engine]
    if initial_engine != "basic_pitch":
        candidates.append("basic_pitch")
    failures: list[dict[str, str]] = []
    for engine in candidates:
        try:
            version, model_hash = engine_version_and_model_hash(engine)
        except TranscriptionError as error:
            failures.append({"engine": engine, "reason": str(error)})
            continue
        key = transcription_cache_key(audio, stem, engine, version, model_hash, options)
        target = cache_root / key
        raw_name = f"raw_{stem}_{engine}.mid"
        metadata_path = target / "metadata.json"
        raw_path = target / raw_name
        if raw_path.is_file() and metadata_path.is_file():
            metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
            return {"stem": stem, "engine": engine, "cache_hit": True, "cache_key": key, "raw_midi": str(raw_path), "device_used": metadata["device_used"], "fallbacks": metadata.get("fallbacks", failures)}
        device = choose_device(options.device)
        staging = Path(tempfile.mkdtemp(prefix=f".{key[:12]}-", dir=cache_root))
        staged_midi = staging / raw_name
        try:
            release_cuda()
            completed = run_worker(engine, audio, staged_midi, device, options)
            log = f"{completed.stdout}\n{completed.stderr}".strip()
            if completed.returncode != 0 and device == "cuda":
                failures.append({"engine": engine, "reason": ("cuda_oom" if is_cuda_oom(log) else "cuda_worker_failed") + "; retried_on_cpu"})
                release_cuda()
                device = "cpu"
                completed = run_worker(engine, audio, staged_midi, device, options)
                log = f"{completed.stdout}\n{completed.stderr}".strip()
            if completed.returncode != 0 or not staged_midi.is_file() or staged_midi.stat().st_size == 0:
                reason = f"worker failed ({completed.returncode}): {log[-1000:]}"
                failures.append({"engine": engine, "reason": reason})
                shutil.rmtree(staging, ignore_errors=True)
                continue
            metadata = {"cache_key": key, "stem_name": stem, "audio": str(audio), "audio_sha256": sha256_file(audio), "engine_name": engine, "engine_version": version, "model_hash": model_hash, "params": asdict(options), "device_used": device, "fallbacks": failures}
            (staging / "metadata.json").write_bytes(canonical_json(metadata))
            try:
                os.replace(staging, target)
            except FileExistsError:
                shutil.rmtree(staging, ignore_errors=True)
            return {"stem": stem, "engine": engine, "cache_hit": False, "cache_key": key, "raw_midi": str(target / raw_name), "device_used": device, "fallbacks": failures}
        finally:
            shutil.rmtree(staging, ignore_errors=True)
            release_cuda()
    raise TranscriptionError(EXIT_CUDA_OOM if any("cuda_oom" in item["reason"] for item in failures) else EXIT_ENGINE_FAILED, f"all engines failed for {stem}: {failures}")


def transcribe_stems(separation_dir: Path, cache_root: Path, stems: tuple[str, ...], options: TranscriptionOptions, minimum_free_bytes: int = 2 * 1024**3) -> list[dict[str, object]]:
    options.validate()
    separation_dir = separation_dir.resolve()
    cache_root = cache_root.resolve()
    ensure_wsl_ext4(cache_root)
    cache_root.mkdir(parents=True, exist_ok=True)
    ensure_disk_space(cache_root, minimum_free_bytes)
    results = []
    for stem in stems:  # Sequential by design: never retain two transcription models in memory.
        results.append(transcribe_one(separation_dir / "stems" / f"{stem}.wav", stem, cache_root, options))
    return results


def worker_main(args: argparse.Namespace) -> int:
    source, output = Path(args.worker_input), Path(args.worker_output)
    try:
        if args.engine == "basic_pitch":
            if args.device == "cpu":
                os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
            import tensorflow as tf
            if args.device == "cuda":
                gpus = tf.config.list_physical_devices("GPU")
                if not gpus:
                    raise RuntimeError("CUDA was requested but TensorFlow cannot see a GPU")
                for gpu in gpus:
                    tf.config.experimental.set_memory_growth(gpu, True)
            from basic_pitch.inference import predict
            _, midi, _ = predict(source, onset_threshold=args.onset_threshold, frame_threshold=args.frame_threshold, minimum_note_length=args.minimum_note_ms, minimum_frequency=args.minimum_frequency, maximum_frequency=args.maximum_frequency, midi_tempo=args.tempo)
            midi.write(str(output))
        elif args.engine == "transkun":
            command = ["transkun", str(source), str(output), "--device", args.device]
            result = subprocess.run(command, text=True, capture_output=True, check=False)
            if result.returncode:
                print(result.stderr or result.stdout, file=sys.stderr)
                return result.returncode
        elif args.engine == "muscriptor":
            result = subprocess.run(["muscriptor", "transcribe", str(source), "--format", "midi", "--output", str(output)], text=True, capture_output=True, check=False)
            if result.returncode:
                print(result.stderr or result.stdout, file=sys.stderr)
                return result.returncode
        else:
            print(f"unsupported worker engine: {args.engine}", file=sys.stderr)
            return EXIT_ENGINE_UNAVAILABLE
    except Exception as error:
        print(f"{type(error).__name__}: {error}", file=sys.stderr)
        return EXIT_ENGINE_FAILED
    return 0 if output.is_file() else EXIT_ENGINE_FAILED


def parse_stems(value: str) -> tuple[str, ...]:
    result = tuple(item.strip() for item in value.split(",") if item.strip())
    if not result or len(result) != len(set(result)):
        raise argparse.ArgumentTypeError("stems must be non-empty and unique")
    return result


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Sequential, pluggable stem-to-MIDI transcription.")
    parser.add_argument("separation_dir", type=Path, nargs="?", default=None)
    parser.add_argument("--cache-dir", type=Path, default=Path("work/cache/transcription"))
    parser.add_argument("--stems", type=parse_stems, default=DEFAULT_STEMS)
    parser.add_argument("--engine", default="auto")
    parser.add_argument("--device", choices=("auto", "cuda", "cpu"), default="auto")
    parser.add_argument("--onset-threshold", type=float, default=0.5)
    parser.add_argument("--frame-threshold", type=float, default=0.3)
    parser.add_argument("--minimum-note-ms", type=float, default=127.7)
    parser.add_argument("--minimum-frequency", type=float)
    parser.add_argument("--maximum-frequency", type=float)
    parser.add_argument("--tempo", type=float, default=120.0)
    parser.add_argument("--min-free-gib", type=float, default=2.0)
    parser.add_argument("--_worker", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--worker-input", help=argparse.SUPPRESS)
    parser.add_argument("--worker-output", help=argparse.SUPPRESS)
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    if args._worker:
        return worker_main(args)
    interrupt_on_sigterm()
    if args.separation_dir is None:
        print("transcribe error: separation_dir is required", file=sys.stderr)
        return EXIT_INVALID_INPUT
    options = TranscriptionOptions(args.engine, args.device, args.onset_threshold, args.frame_threshold, args.minimum_note_ms, args.minimum_frequency, args.maximum_frequency, args.tempo)
    try:
        results = transcribe_stems(args.separation_dir, args.cache_dir, args.stems, options, int(args.min_free_gib * 1024**3))
    except TranscriptionError as error:
        print(f"transcribe error: {error}", file=sys.stderr)
        return error.code
    print(json.dumps({"artifacts": results}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
