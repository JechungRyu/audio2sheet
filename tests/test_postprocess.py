from pathlib import Path

import pretty_midi

from backend.postprocess import PostprocessOptions, clean_filename, clean_notes, postprocess_cache_key


def note(pitch: int, start: float, end: float, velocity: int = 100) -> pretty_midi.Note:
    return pretty_midi.Note(pitch=pitch, start=start, end=end, velocity=velocity)


def test_short_quiet_and_octave_spike_notes_are_removed() -> None:
    notes = [note(60, 0, 0.5), note(72, 0.51, 0.6), note(61, 0.61, 1.1), note(64, 1.2, 1.22), note(67, 1.3, 1.8, 10)]
    output, stats = clean_notes(notes, PostprocessOptions(minimum_note_ms=50, minimum_velocity=20), None)
    assert [item.pitch for item in output] == [60, 61]
    assert stats["removed_octave_spikes"] == 1
    assert stats["removed_short_or_quiet"] == 2


def test_cache_key_and_filename_are_parameter_specific(tmp_path: Path) -> None:
    raw = tmp_path / "raw_bass_basic_pitch.mid"
    raw.write_bytes(b"midi")
    assert clean_filename(raw) == "clean_bass_basic_pitch.mid"
    assert postprocess_cache_key(raw, PostprocessOptions()) != postprocess_cache_key(raw, PostprocessOptions(grid="1/16"))


def test_octave_overlaps_keep_the_lower_note_unless_upper_is_louder() -> None:
    options = PostprocessOptions(remove_octave_overlaps=True)

    def pitches(*notes: pretty_midi.Note) -> list[int]:
        return [item.pitch for item in clean_notes(list(notes), options, None)[0]]

    assert pitches(note(28, 0, 1.0, 90), note(40, 0.05, 0.4, 45)) == [28]
    assert pitches(note(28, 0, 0.3, 50), note(40, 0, 0.5, 80)) == [40]
    assert pitches(note(28, 0, 1.0, 90), note(40, 0, 0.5, 40), note(52, 0, 0.5, 40)) == [28]
    assert pitches(note(28, 0, 0.5), note(40, 0.5, 1.0)) == [28, 40]  # played in turn
    assert pitches(note(28, 0, 0.5), note(40, 0.4, 0.9)) == [28, 40]  # ringing into the next
    assert pitches(note(28, 0, 0.5), note(35, 0, 0.5)) == [28, 35]  # not an octave
    untouched, _ = clean_notes([note(28, 0, 1.0), note(40, 0, 1.0)], PostprocessOptions(), None)
    assert len(untouched) == 2
