"""Run every transcription engine on the same WAV cases and record the results.

    uv run python -m tools.benchmark_transcription --separation work/cache/separation/<key>
"""
from __future__ import annotations

import argparse
import json
import subprocess
import tempfile
import time
from pathlib import Path

import mir_eval
import numpy as np
import pretty_midi
import soundfile

from backend.postprocess import PostprocessOptions, clean_notes
from backend.runner import gpu_used_mib, stop_group, tree_rss
from backend.transcribe import TranscriptionError, TranscriptionOptions, engine_version_and_model_hash, is_cuda_oom, worker_command, worker_environment

ENGINES = ("basic_pitch", "transkun", "muscriptor", "yourmt3")
SAMPLE_RATE = 44_100
QUIET_VELOCITY = 40  # notes this faint are suspected to be ghosts
ENGINE_TIMEOUT_SECONDS = 600


def synthetic_case(directory: Path) -> tuple[Path, Path]:
    """A piano-like 30 s clip with known notes, for an accuracy check."""
    rng = np.random.default_rng(0)
    midi = pretty_midi.PrettyMIDI()
    part = pretty_midi.Instrument(program=0)
    audio = np.zeros(31 * SAMPLE_RATE)
    for step in range(60):
        start = step * 0.5
        root = int(rng.integers(48, 72))
        for pitch in [root] + ([root + 4, root + 7] if step % 4 == 0 else []):
            part.notes.append(pretty_midi.Note(90, pitch, start, start + 0.45))
            t = np.arange(int(0.45 * SAMPLE_RATE)) / SAMPLE_RATE
            tone = sum(np.sin(2 * np.pi * pretty_midi.note_number_to_hz(pitch) * h * t) / h**2 for h in range(1, 6))
            envelope = np.minimum(1, t / 0.005) * np.exp(-4 * t) * np.minimum(1, (0.45 - t) / 0.02)
            first = int(start * SAMPLE_RATE)
            audio[first:first + len(t)] += tone * envelope
    midi.instruments.append(part)
    wav, reference = directory / "synth_piano_30s.wav", directory / "synth_piano_30s.mid"
    soundfile.write(wav, 0.8 * audio / np.abs(audio).max(), SAMPLE_RATE, subtype="PCM_16")
    midi.write(str(reference))
    return wav, reference


def clip_cases(separation: Path, directory: Path, offset: float) -> list[tuple[str, str, Path, Path | None]]:
    stems = {path.stem: soundfile.read(path, always_2d=True)[0] for path in sorted((separation / "stems").glob("*.wav"))}
    length = min(map(len, stems.values()))
    mix = np.clip(sum(audio[:length] for audio in stems.values()), -1, 1)
    cases = []
    for name, stem, audio, seconds in (("bass_stem_30s", "bass", stems["bass"], 30), ("other_stem_30s", "other", stems["other"], 30),
                                       ("mix_30s", "other", mix, 30), ("band_mix_60s", "other", mix, 60)):
        start = int(offset * SAMPLE_RATE)
        path = directory / f"{name}.wav"
        soundfile.write(path, audio[start:start + seconds * SAMPLE_RATE], SAMPLE_RATE, subtype="PCM_16")
        cases.append((name, stem, path, None))
    return cases


def note_metrics(midi_path: Path, reference: Path | None) -> dict:
    notes = sorted((n for i in pretty_midi.PrettyMIDI(str(midi_path)).instruments for n in i.notes), key=lambda n: (n.start, n.pitch))
    _, removed = clean_notes([pretty_midi.Note(n.velocity, n.pitch, n.start, n.end) for n in notes],
                             PostprocessOptions(minimum_note_ms=0, minimum_velocity=0, remove_octave_overlaps=True), None)
    count = len(notes)
    result = {
        "notes": count,
        "octave_outlier_ratio": round((removed["removed_octave_overlaps"] + removed["removed_octave_spikes"]) / count, 4) if count else 0.0,
        "ghost_suspect_ratio": round(sum(n.velocity < QUIET_VELOCITY for n in notes) / count, 4) if count else 0.0,
    }
    if reference and count:
        truth = [n for i in pretty_midi.PrettyMIDI(str(reference)).instruments for n in i.notes]

        def arrays(items):
            return np.array([[n.start, n.end] for n in items]), np.array([pretty_midi.note_number_to_hz(n.pitch) for n in items])

        precision, recall, f1, _ = mir_eval.transcription.precision_recall_f1_overlap(*arrays(truth), *arrays(notes), offset_ratio=None)
        result |= {"onset_precision": round(precision, 4), "onset_recall": round(recall, 4), "onset_f1": round(f1, 4)}
    return result


def measure(command: list[str], environment: dict[str, str], log: Path) -> dict:
    baseline = gpu_used_mib()
    peak_rss, peak_gpu, started = 0, baseline, time.monotonic()
    with log.open("wb") as stream:
        process = subprocess.Popen(command, env=environment, stdout=stream, stderr=subprocess.STDOUT, start_new_session=True)
        try:
            while process.poll() is None and time.monotonic() - started < ENGINE_TIMEOUT_SECONDS:
                peak_rss = max(peak_rss, tree_rss(process.pid))
                used = gpu_used_mib()
                if used is not None:
                    peak_gpu = max(peak_gpu or 0, used)
                time.sleep(0.2)
        finally:
            if process.poll() is None:
                stop_group(process)
    return {"exit_code": process.returncode, "elapsed_seconds": round(time.monotonic() - started, 3),
            "peak_rss_bytes": peak_rss, "baseline_gpu_memory_mib": baseline, "peak_gpu_memory_mib": peak_gpu}


def run_engine(engine: str, audio: Path, reference: Path | None, directory: Path, device: str) -> dict:
    try:
        version, _ = engine_version_and_model_hash(engine)
    except TranscriptionError as error:
        return {"engine": engine, "status": "unavailable", "reason": str(error)}
    output, log = directory / f"{audio.stem}_{engine}.mid", directory / f"{audio.stem}_{engine}.log"
    fallback = None
    for attempt in ([device, "cpu"] if device == "cuda" else [device]):
        run = measure(worker_command(engine, audio, output, attempt, TranscriptionOptions()), worker_environment(engine, attempt), log)
        if run["exit_code"] == 0 and output.is_file():
            return {"engine": engine, "version": version, "status": "ok", "device_used": attempt, "fallback": fallback, **run, **note_metrics(output, reference)}
        fallback = "cuda_oom" if is_cuda_oom(log.read_text(errors="replace")) else f"{attempt}_failed"
    return {"engine": engine, "version": version, "status": "failed", "fallback": fallback, **run}


def main() -> int:
    parser = argparse.ArgumentParser(description="Benchmark the transcription engines on identical WAV inputs.")
    parser.add_argument("--separation", type=Path, help="separation cache entry to cut stem and mix clips from")
    parser.add_argument("--offset", type=float, default=60.0, help="start of the clips in seconds")
    parser.add_argument("--case", action="append", default=[], metavar="NAME=WAV[,REF.mid]", help="extra WAV, optionally with reference MIDI")
    parser.add_argument("--engines", default=",".join(ENGINES))
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--output", type=Path, default=Path("work/benchmark/results.json"))
    args = parser.parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="bench-", dir=args.output.parent) as temporary:
        directory = Path(temporary)
        wav, reference = synthetic_case(directory)
        cases = [("synth_piano_30s", "piano", wav, reference)]
        if args.separation:
            cases += clip_cases(args.separation, directory, args.offset)
        for value in args.case:
            name, _, paths = value.partition("=")
            audio, _, truth = paths.partition(",")
            cases.append((name, name, Path(audio).resolve(), Path(truth).resolve() if truth else None))
        results = []
        for name, stem, audio, truth in cases:  # one engine process at a time
            for engine in args.engines.split(","):
                record = {"case": name, "stem": stem, "duration_seconds": round(soundfile.info(audio).duration, 2),
                          **run_engine(engine, audio, truth, directory, args.device)}
                results.append(record)
                print(json.dumps(record), flush=True)
    report = {"created": time.strftime("%Y-%m-%dT%H:%M:%S"), "device_requested": args.device, "offset_seconds": args.offset,
              "quiet_velocity": QUIET_VELOCITY, "results": results}
    args.output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"wrote {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
