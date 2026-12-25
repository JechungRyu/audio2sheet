from pathlib import Path

from backend.transcribe import TranscriptionOptions, selected_engine, transcription_cache_key


def test_piano_auto_selects_transkun() -> None:
    assert selected_engine("piano", "auto") == "transkun"
    assert selected_engine("keys", "auto") == "transkun"
    assert selected_engine("bass", "auto") == "basic_pitch"


def test_transcription_cache_key_includes_engine_and_parameters(tmp_path: Path) -> None:
    audio = tmp_path / "stem.wav"
    audio.write_bytes(b"stem")
    baseline = transcription_cache_key(audio, "bass", "basic_pitch", "1", "model", TranscriptionOptions())
    assert baseline != transcription_cache_key(audio, "bass", "transkun", "1", "model", TranscriptionOptions())
    assert baseline != transcription_cache_key(audio, "bass", "basic_pitch", "1", "model", TranscriptionOptions(onset_threshold=0.6))
