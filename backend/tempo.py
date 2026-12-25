"""Estimate a constant tempo and beat position from separated stems (CPU only)."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import sys
import tempfile
from pathlib import Path
from typing import Sequence

import numpy as np

from backend.audio_prep import canonical_json, ensure_disk_space, ensure_wsl_ext4, interrupt_on_sigterm, sha256_file

EXIT_INVALID_INPUT = 2
EXIT_TEMPO_FAILED = 15
SAMPLE_RATE = 22_050
STEMS = ("drums", "bass", "other", "vocals")
DEFAULT_TEMPO = 120.0
MINIMUM_BEATS = 16
SILENCE_RMS = 0.005
# Beat scatter around a constant tempo, as a fraction of one beat.
STEADY_JITTER = 0.08


def fit_beats(beats: np.ndarray) -> tuple[float, float]:
    """Return (bpm, jitter) of the best constant tempo through the beat times."""
    intervals = np.diff(beats)
    # A skipped beat counts as two steps instead of bending the fitted line.
    index = np.concatenate([[0], np.cumsum(np.maximum(1, np.round(intervals / np.median(intervals))))])
    period, start = np.polyfit(index, beats, 1)
    jitter = np.std(beats - (start + period * index)) / period
    return float(60 / period), float(jitter)


def phase_correction(onsets: np.ndarray, bpm: float, anchor: float) -> float:
    """Seconds to move the grid so it sits on the onsets, or 0 if they do not agree.

    The beat tracker works in 23 ms frames; finely timed onsets are more precise.
    """
    if len(onsets) < MINIMUM_BEATS:
        return 0.0
    step = 60 / bpm / 4
    mean = np.exp(2j * np.pi * (onsets - anchor) / step).mean()
    return float(np.angle(mean) / (2 * np.pi) * step) if abs(mean) > 0.5 else 0.0


def choose_candidate(signals: dict[str, np.ndarray]) -> dict | None:
    """Beat-track each signal and keep the one with the steadiest beats."""
    import librosa

    best: dict | None = None
    for name, samples in signals.items():
        if np.sqrt(np.mean(samples**2)) < SILENCE_RMS:
            continue
        _, beats = librosa.beat.beat_track(y=samples, sr=SAMPLE_RATE, units="time")
        if len(beats) < MINIMUM_BEATS:
            continue
        bpm, jitter = fit_beats(beats)
        if best is None or jitter < best["jitter"]:
            best = {"source": name, "bpm": bpm, "jitter": jitter, "beats": [round(float(b), 4) for b in beats]}
    if best is not None:
        onsets = librosa.onset.onset_detect(y=signals[best["source"]], sr=SAMPLE_RATE, hop_length=128, units="time")
        shift = phase_correction(onsets, best["bpm"], best["beats"][0])
        best["beats"] = [round(b + shift, 4) for b in best["beats"]]
    return best


def analyze(separation_dir: Path, cache_root: Path) -> tuple[dict | None, bool, str]:
    import librosa

    paths = {name: separation_dir / "stems" / f"{name}.wav" for name in STEMS}
    paths = {name: path for name, path in paths.items() if path.is_file()}
    if not paths:
        raise ValueError(f"no stems found in {separation_dir}")
    ensure_wsl_ext4(cache_root)
    cache_root.mkdir(parents=True, exist_ok=True)
    ensure_disk_space(cache_root, 64 * 1024**2)
    key = hashlib.sha256(canonical_json({"schema": "tempo_v2", "stems": {n: sha256_file(p) for n, p in paths.items()}})).hexdigest()
    target = cache_root / key
    if (target / "metadata.json").is_file():
        return json.loads((target / "metadata.json").read_text(encoding="utf-8"))["analysis"], True, key

    audio = {name: librosa.load(path, sr=SAMPLE_RATE)[0] for name, path in paths.items()}
    length = min(map(len, audio.values()))
    signals = {name: audio[name][:length] for name in ("drums", "bass") if name in audio}
    signals["mix"] = sum(samples[:length] for samples in audio.values())
    result = choose_candidate(signals)

    staging = Path(tempfile.mkdtemp(prefix=f".{key[:12]}-", dir=cache_root))
    try:
        (staging / "metadata.json").write_bytes(canonical_json({"cache_key": key, "analysis": result}))
        try:
            os.replace(staging, target)
        except OSError:
            if not (target / "metadata.json").is_file():
                raise
    finally:
        shutil.rmtree(staging, ignore_errors=True)
    return result, False, key


def resolve_timing(analysis: dict | None, tempo: float | None, multiplier: float) -> dict:
    """Combine the estimate with a manual tempo and the half/double correction."""
    if tempo is None:
        if analysis is None:
            tempo, source = DEFAULT_TEMPO, "default"
        else:
            tempo, source = analysis["bpm"], analysis["source"]
    else:
        source = "manual"
    tempo *= multiplier
    anchor = 0.0
    if analysis:
        # Average phase of the first tracked beats (early ones drift least when extrapolated).
        period = 60 / tempo
        phases = np.exp(2j * np.pi * np.array(analysis["beats"][:MINIMUM_BEATS]) / period)
        anchor = float(np.angle(phases.mean()) / (2 * np.pi) % 1 * period)
    steady = bool(analysis) and analysis["jitter"] <= STEADY_JITTER
    return {"tempo": round(tempo, 2), "beat_anchor": round(anchor, 4), "source": source, "steady": steady}


def main(argv: Sequence[str] | None = None) -> int:
    interrupt_on_sigterm()
    parser = argparse.ArgumentParser(description="Estimate tempo and beat position from a separation directory.")
    parser.add_argument("separation_dir", type=Path)
    parser.add_argument("--analysis", type=Path, help="reuse a saved analysis instead of reading the stems")
    parser.add_argument("--cache-dir", type=Path, default=Path("work/cache/tempo"))
    parser.add_argument("--tempo", type=float, help="skip estimation of the BPM and use this value")
    parser.add_argument("--multiplier", type=float, default=1.0, choices=(0.5, 1.0, 2.0))
    args = parser.parse_args(argv)
    if args.tempo is not None and args.tempo <= 0:
        print("tempo error: tempo must be positive", file=sys.stderr)
        return EXIT_INVALID_INPUT
    try:
        if args.analysis:
            analysis, cache_hit, key = json.loads(args.analysis.read_text(encoding="utf-8"))["analysis"], True, None
        else:
            analysis, cache_hit, key = analyze(args.separation_dir.resolve(), args.cache_dir.resolve())
    except Exception as error:
        print(f"tempo error: {type(error).__name__}: {error}", file=sys.stderr)
        return EXIT_TEMPO_FAILED
    print(json.dumps({**resolve_timing(analysis, args.tempo, args.multiplier), "cache_hit": cache_hit, "cache_key": key}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
