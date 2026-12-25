from pathlib import Path

from backend.audio_prep import PrepOptions, cache_key, ensure_wsl_ext4


def test_cache_key_changes_with_options(tmp_path: Path) -> None:
    audio = tmp_path / "input.bin"
    audio.write_bytes(b"audio")
    assert cache_key(audio, PrepOptions()) != cache_key(audio, PrepOptions(channels=1))


def test_windows_audio_cache_is_rejected() -> None:
    try:
        ensure_wsl_ext4(Path("/mnt/c/audio2sheet-work"))
    except Exception as error:
        assert "WSL ext4" in str(error)
    else:
        raise AssertionError("/mnt/c should be rejected")
