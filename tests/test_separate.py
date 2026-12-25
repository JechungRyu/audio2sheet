from pathlib import Path

import pytest

from backend.separate import (
    EXIT_MODEL_UNAVAILABLE,
    SeparationError,
    SeparationOptions,
    model_hash,
    parse_stems,
    separation_cache_key,
)


def test_cache_key_changes_with_segment_and_model_hash(tmp_path: Path) -> None:
    audio = tmp_path / "input.wav"
    audio.write_bytes(b"audio")
    baseline = separation_cache_key(audio, SeparationOptions(), "model-a")
    assert baseline != separation_cache_key(audio, SeparationOptions(segment_seconds=6), "model-a")
    assert baseline != separation_cache_key(audio, SeparationOptions(), "model-b")


def test_offline_model_repo_is_required(tmp_path: Path) -> None:
    with pytest.raises(SeparationError) as raised:
        model_hash("htdemucs", tmp_path / "absent")
    assert raised.value.code == EXIT_MODEL_UNAVAILABLE


def test_builtin_test_model_does_not_need_weights(tmp_path: Path) -> None:
    assert model_hash("demucs_unittest", tmp_path / "absent") == "builtin-demucs-unittest"


def test_stem_parser_rejects_duplicates() -> None:
    with pytest.raises(Exception):
        parse_stems("vocals,vocals")
