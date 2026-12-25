from pathlib import Path

import numpy as np
import pretty_midi
import pytest

from backend.export_score import score_origin
from backend.postprocess import PostprocessOptions, clean_notes
from backend.tempo import SAMPLE_RATE, choose_candidate, fit_beats, phase_correction, resolve_timing
from backend.transcribe import add_tf_gpu_libraries


def clicks(bpm: float, first: float, seconds: float = 30.0) -> np.ndarray:
    audio = np.zeros(int(seconds * SAMPLE_RATE), dtype=np.float32)
    burst = np.random.default_rng(0).uniform(-0.8, 0.8, 600).astype(np.float32) * np.linspace(1, 0, 600, dtype=np.float32)
    for time in np.arange(first, seconds - 0.1, 60 / bpm):
        start = int(time * SAMPLE_RATE)
        audio[start:start + 600] = burst
    return audio


def test_click_track_tempo_and_phase_are_recovered() -> None:
    analysis = choose_candidate({"drums": clicks(96, 0.4), "bass": np.zeros(SAMPLE_RATE * 30, dtype=np.float32)})
    timing = resolve_timing(analysis, None, 1.0)
    assert timing["source"] == "drums" and timing["steady"]
    assert timing["tempo"] == pytest.approx(96, abs=0.5)
    assert timing["beat_anchor"] == pytest.approx(0.4, abs=0.05)
    assert resolve_timing(analysis, None, 2.0)["tempo"] == pytest.approx(192, abs=1)


def test_missed_beats_do_not_change_tempo() -> None:
    beats = np.delete(np.arange(40) * 0.5, [7, 8, 20])
    bpm, jitter = fit_beats(beats)
    assert bpm == pytest.approx(120) and jitter < 1e-6


def test_silence_falls_back_to_default() -> None:
    assert choose_candidate({"drums": np.zeros(SAMPLE_RATE, dtype=np.float32)}) is None
    assert resolve_timing(None, None, 1.0) == {"tempo": 120.0, "beat_anchor": 0.0, "source": "default", "steady": False}


def test_quantize_grid_starts_at_beat_anchor() -> None:
    notes = [pretty_midi.Note(100, 60, 1.22, 1.71)]
    output, _ = clean_notes(notes, PostprocessOptions(grid="1/8", tempo=120, beat_anchor=0.2), 0.25)
    assert (output[0].start, output[0].end) == pytest.approx((1.2, 1.7))


def test_score_origin_is_bar_line_at_or_before_zero() -> None:
    assert score_origin(120, 0.0) == 0.0
    assert score_origin(120, 0.5) == pytest.approx(-1.5)
    assert score_origin(120, 4.5) == pytest.approx(-1.5)


def test_tf_gpu_environment_uses_vendor_cudnn_only(tmp_path: Path) -> None:
    environment = {"PATH": "/usr/bin"}
    add_tf_gpu_libraries(environment, tmp_path)
    assert environment == {"PATH": "/usr/bin"}
    (tmp_path / "nvidia/cudnn/lib").mkdir(parents=True)
    (tmp_path / "nvidia/cuda_nvcc/bin").mkdir(parents=True)
    add_tf_gpu_libraries(environment, tmp_path)
    libraries = environment["LD_LIBRARY_PATH"].split(":")
    assert libraries[0] == str(tmp_path / "nvidia/cudnn/lib")
    assert not any(path.endswith("site-packages/nvidia/cudnn/lib") for path in libraries)


def test_grid_is_moved_onto_consistent_onsets_only() -> None:
    onsets = np.arange(40) * 0.125 + 0.1
    assert phase_correction(onsets, 120, 0.12) == pytest.approx(-0.02, abs=1e-6)
    assert phase_correction(np.random.default_rng(0).uniform(0, 30, 400), 120, 0.0) == 0.0
