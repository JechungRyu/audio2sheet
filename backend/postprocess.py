"""Non-destructive MIDI cleanup with parameter-addressed cache artifacts."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import sys
import tempfile
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Sequence

import pretty_midi

from backend.audio_prep import canonical_json, ensure_disk_space, ensure_wsl_ext4, interrupt_on_sigterm, sha256_file


EXIT_INVALID_INPUT = 2
EXIT_MIDI_FAILED = 13
# A note an octave above another is normally a detected overtone, unless it is clearly louder.
LOUDER_UPPER_RATIO = 1.25
OVERLAP_FRACTION = 0.5


class PostprocessError(RuntimeError):
    def __init__(self, code: int, message: str) -> None:
        super().__init__(message)
        self.code = code


@dataclass(frozen=True)
class PostprocessOptions:
    minimum_note_ms: float = 80.0
    minimum_velocity: int = 20
    grid: str = "off"
    octave_spike_max_note_ms: float = 300.0
    octave_spike_max_gap_ms: float = 200.0
    octave_neighbor_tolerance: int = 2
    tempo: float | None = None  # None keeps the tempo stored in the raw MIDI
    beat_anchor: float = 0.0  # seconds at which some beat falls; the grid starts here
    remove_octave_overlaps: bool = False  # for monophonic parts such as bass

    def validate(self) -> None:
        if self.tempo is not None and self.tempo <= 0:
            raise PostprocessError(EXIT_INVALID_INPUT, "tempo must be positive")
        if self.minimum_note_ms < 0 or self.octave_spike_max_note_ms < 0 or self.octave_spike_max_gap_ms < 0:
            raise PostprocessError(EXIT_INVALID_INPUT, "time thresholds must be non-negative")
        if not 0 <= self.minimum_velocity <= 127:
            raise PostprocessError(EXIT_INVALID_INPUT, "minimum velocity must be in [0, 127]")
        if self.grid not in {"off", "1/8", "1/16", "triplet"}:
            raise PostprocessError(EXIT_INVALID_INPUT, "grid must be off, 1/8, 1/16, or triplet")
        if self.octave_neighbor_tolerance < 0:
            raise PostprocessError(EXIT_INVALID_INPUT, "octave neighbor tolerance must be non-negative")


def clean_filename(raw_midi: Path) -> str:
    if raw_midi.name.startswith("raw_"):
        return "clean_" + raw_midi.name[len("raw_"):]
    return f"clean_{raw_midi.stem}.mid"


def postprocess_cache_key(raw_midi: Path, options: PostprocessOptions) -> str:
    payload = {"schema": "midi_postprocess_v3", "raw_midi_sha256": sha256_file(raw_midi), "params": asdict(options)}
    return hashlib.sha256(canonical_json(payload)).hexdigest()


def quantization_step(midi: pretty_midi.PrettyMIDI, grid: str, tempo: float | None = None) -> float | None:
    if grid == "off":
        return None
    _, tempi = midi.get_tempo_changes()
    bpm = tempo or (float(tempi[0]) if len(tempi) else 120.0)
    beat = 60.0 / bpm
    return {"1/8": beat / 2, "1/16": beat / 4, "triplet": beat / 3}[grid]


def is_octave_spike(notes: list[pretty_midi.Note], index: int, options: PostprocessOptions) -> bool:
    """Detect a short, isolated octave note between two near-identical pitches.

    It intentionally drops only high-confidence artifacts; real octave melodies
    generally do not immediately return to the same pitch within this window.
    """
    if index == 0 or index == len(notes) - 1:
        return False
    previous, current, following = notes[index - 1], notes[index], notes[index + 1]
    maximum_gap = options.octave_spike_max_gap_ms / 1000
    if current.end - current.start > options.octave_spike_max_note_ms / 1000:
        return False
    if current.start - previous.end > maximum_gap or following.start - current.end > maximum_gap:
        return False
    if abs(previous.pitch - following.pitch) > options.octave_neighbor_tolerance:
        return False
    return abs(current.pitch - previous.pitch) >= 11 and abs(current.pitch - following.pitch) >= 11


def drop_octave_overlaps(notes: list[pretty_midi.Note]) -> list[pretty_midi.Note]:
    """Keep one of two simultaneous notes that are one or two octaves apart.

    ``notes`` must be sorted by start. Notes must share most of the shorter one's
    duration, so octaves played one after another are kept.
    """
    removed: set[int] = set()
    for index, first in enumerate(notes):
        for other in range(index + 1, len(notes)):
            second = notes[other]
            if second.start >= first.end or index in removed:
                break
            if other in removed or abs(first.pitch - second.pitch) not in (12, 24):
                continue
            shared = min(first.end, second.end) - second.start
            if shared <= OVERLAP_FRACTION * min(first.end - first.start, second.end - second.start):
                continue
            (low, low_index), (high, high_index) = sorted(((first, index), (second, other)), key=lambda item: item[0].pitch)
            removed.add(low_index if high.velocity > low.velocity * LOUDER_UPPER_RATIO else high_index)
    return [note for index, note in enumerate(notes) if index not in removed]


def clean_notes(notes: list[pretty_midi.Note], options: PostprocessOptions, step: float | None) -> tuple[list[pretty_midi.Note], dict[str, int]]:
    source = sorted(notes, key=lambda note: (note.start, note.end, note.pitch))
    duration_seconds = options.minimum_note_ms / 1000
    filtered = [note for note in source if note.end - note.start >= duration_seconds and note.velocity >= options.minimum_velocity]
    single = drop_octave_overlaps(filtered) if options.remove_octave_overlaps else filtered
    without_spikes = [note for index, note in enumerate(single) if not is_octave_spike(single, index, options)]
    if step is not None:
        for note in without_spikes:
            original_duration = note.end - note.start
            snap = lambda time: options.beat_anchor + round((time - options.beat_anchor) / step) * step
            end = snap(note.end)
            note.start = max(0.0, snap(note.start))
            note.end = max(note.start + min(step, max(original_duration, duration_seconds)), end)
    return without_spikes, {"input_notes": len(source), "removed_short_or_quiet": len(source) - len(filtered), "removed_octave_overlaps": len(filtered) - len(single), "removed_octave_spikes": len(single) - len(without_spikes), "output_notes": len(without_spikes)}


def postprocess_midi(raw_midi: Path, cache_root: Path, options: PostprocessOptions, minimum_free_bytes: int = 512 * 1024**2) -> tuple[Path, bool, str, dict[str, int]]:
    raw_midi, cache_root = raw_midi.resolve(), cache_root.resolve()
    options.validate()
    if not raw_midi.is_file():
        raise PostprocessError(EXIT_INVALID_INPUT, f"raw MIDI does not exist: {raw_midi}")
    ensure_wsl_ext4(cache_root)
    cache_root.mkdir(parents=True, exist_ok=True)
    ensure_disk_space(cache_root, minimum_free_bytes)
    key = postprocess_cache_key(raw_midi, options)
    target = cache_root / key
    output = target / clean_filename(raw_midi)
    metadata_path = target / "metadata.json"
    if output.is_file() and metadata_path.is_file():
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        return output, True, key, metadata["statistics"]
    staging = Path(tempfile.mkdtemp(prefix=f".{key[:12]}-", dir=cache_root))
    try:
        try:
            midi = pretty_midi.PrettyMIDI(str(raw_midi))
        except Exception as error:
            raise PostprocessError(EXIT_MIDI_FAILED, f"unable to read MIDI: {error}") from error
        step = quantization_step(midi, options.grid, options.tempo)
        totals = {"input_notes": 0, "removed_short_or_quiet": 0, "removed_octave_overlaps": 0, "removed_octave_spikes": 0, "output_notes": 0}
        for instrument in midi.instruments:
            instrument.notes, statistics = clean_notes(instrument.notes, options, step)
            for name, value in statistics.items():
                totals[name] += value
        if options.tempo is not None:
            retimed = pretty_midi.PrettyMIDI(initial_tempo=options.tempo)
            retimed.instruments = midi.instruments
            midi = retimed
        staged_output = staging / clean_filename(raw_midi)
        midi.write(str(staged_output))
        (staging / "metadata.json").write_bytes(canonical_json({"cache_key": key, "raw_midi": str(raw_midi), "raw_midi_sha256": sha256_file(raw_midi), "params": asdict(options), "statistics": totals}))
        try:
            os.replace(staging, target)
        except FileExistsError:
            shutil.rmtree(staging, ignore_errors=True)
        if not output.is_file():
            raise PostprocessError(EXIT_MIDI_FAILED, "cache publish failed")
        return output, False, key, totals
    except BaseException:
        shutil.rmtree(staging, ignore_errors=True)
        raise


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Create a cached clean MIDI without modifying raw MIDI.")
    parser.add_argument("raw_midi", type=Path)
    parser.add_argument("--cache-dir", type=Path, default=Path("work/cache/postprocess"))
    parser.add_argument("--minimum-note-ms", type=float, default=80.0)
    parser.add_argument("--minimum-velocity", type=int, default=20)
    parser.add_argument("--grid", choices=("off", "1/8", "1/16", "triplet"), default="off")
    parser.add_argument("--octave-spike-max-note-ms", type=float, default=300.0)
    parser.add_argument("--octave-spike-max-gap-ms", type=float, default=200.0)
    parser.add_argument("--octave-neighbor-tolerance", type=int, default=2)
    parser.add_argument("--tempo", type=float)
    parser.add_argument("--beat-anchor", type=float, default=0.0)
    parser.add_argument("--remove-octave-overlaps", action="store_true")
    parser.add_argument("--min-free-gib", type=float, default=0.5)
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    interrupt_on_sigterm()
    args = parse_args(argv)
    options = PostprocessOptions(args.minimum_note_ms, args.minimum_velocity, args.grid, args.octave_spike_max_note_ms, args.octave_spike_max_gap_ms, args.octave_neighbor_tolerance, args.tempo, args.beat_anchor, args.remove_octave_overlaps)
    try:
        output, cache_hit, key, statistics = postprocess_midi(args.raw_midi, args.cache_dir, options, int(args.min_free_gib * 1024**3))
    except PostprocessError as error:
        print(f"postprocess error: {error}", file=sys.stderr)
        return error.code
    print(json.dumps({"output": str(output), "cache_hit": cache_hit, "cache_key": key, "statistics": statistics}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
