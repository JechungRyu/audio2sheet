"""Clean MIDI -> combined MusicXML + MIDI score, cached by input hash."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import sys
import tempfile
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Sequence

import pretty_midi

from backend.audio_prep import canonical_json, ensure_disk_space, ensure_wsl_ext4, interrupt_on_sigterm, sha256_file


EXIT_INVALID_INPUT = 2
EXIT_EXPORT_FAILED = 14
# General MIDI programs, so viewers pick a sensible instrument per stem.
BASS_TUNING = (43, 38, 33, 28)  # open G2 D2 A1 E1; MusicXML string 1 is the highest
MAX_FRET = 24
STEM_PROGRAMS = {"bass": 33, "vocals": 52, "guitar": 25, "piano": 0, "keys": 0, "other": 0, "drums": 0}


class ExportError(RuntimeError):
    def __init__(self, code: int, message: str) -> None:
        super().__init__(message)
        self.code = code


def score_origin(tempo: float, beat_anchor: float) -> float:
    """Latest bar line at or before 0 s, in 4/4, given a downbeat at ``beat_anchor``."""
    bar = 4 * 60 / tempo
    phase = beat_anchor % bar
    return phase - bar if phase > 1e-6 else 0.0


def export_cache_key(parts: Sequence[tuple[str, Path]], tempo: float, beat_anchor: float = 0.0) -> str:
    payload = {"schema": "score_export_v4", "tempo": tempo, "beat_anchor": beat_anchor, "parts": [[name, sha256_file(path)] for name, path in parts]}
    return hashlib.sha256(canonical_json(payload)).hexdigest()


def merge_midi(parts: Sequence[tuple[str, Path]], tempo: float) -> pretty_midi.PrettyMIDI:
    """Combine per-stem MIDI files into one file, keeping performance timing."""
    merged = pretty_midi.PrettyMIDI(initial_tempo=tempo)
    for name, path in parts:
        instrument = pretty_midi.Instrument(program=STEM_PROGRAMS.get(name, 0), name=name)
        for source in pretty_midi.PrettyMIDI(str(path)).instruments:
            instrument.notes.extend(source.notes)
        instrument.notes.sort(key=lambda note: (note.start, note.pitch))
        merged.instruments.append(instrument)
    return merged


def build_score(merged: pretty_midi.PrettyMIDI, tempo: float, origin: float = 0.0):
    """Build notation on a 1/16 + triplet grid; MIDI export keeps the unsnapped timing."""
    from music21 import chord, clef, instrument, metadata, meter, note, stream, tempo as m21tempo

    def snap(seconds: float) -> int:
        return round((seconds - origin) * tempo / 60 * 4)  # sixteenth-note ticks

    score = stream.Score()
    score.metadata = metadata.Metadata(title="audio2sheet", composer="")
    total = max([snap(n.end) for i in merged.instruments for n in i.notes] or [16])
    for index, source in enumerate(merged.instruments):
        # One rhythmic voice per part: notes sharing an onset form a chord, and each
        # chord is cut at the next onset. This stays readable for noisy transcriptions.
        onsets: dict[int, dict[int, int]] = {}
        for item in source.notes:
            start = snap(item.start)
            end = max(start + 1, snap(item.end))
            chord_notes = onsets.setdefault(start, {})
            chord_notes[item.pitch] = max(end, chord_notes.get(item.pitch, 0))
        part = stream.Part()
        part.id = f"P{index + 1}"
        part.partName = source.name
        part_instrument = instrument.Instrument()
        part_instrument.partName = source.name
        part_instrument.midiProgram = source.program
        part.insert(0, part_instrument)
        part.insert(0, clef.Bass8vbClef() if source.name == "bass" else clef.TrebleClef())
        part.insert(0, meter.TimeSignature("4/4"))
        if index == 0:
            part.insert(0, m21tempo.MetronomeMark(number=tempo))
        starts = sorted(onsets)
        for position, start in enumerate(starts):
            end = max(onsets[start].values())
            if position + 1 < len(starts):
                end = min(end, starts[position + 1])
            pitches = sorted(onsets[start])
            element = note.Note(pitches[0]) if len(pitches) == 1 else chord.Chord(pitches)
            element.quarterLength = (end - start) / 4
            part.insert(start / 4, element)
        # Pad every part to the same number of bars.
        length = -(-total // 16) * 4
        if part.highestTime < length:
            rest = note.Rest()
            rest.quarterLength = length - part.highestTime
            part.insert(part.highestTime, rest)
        part.makeRests(fillGaps=True, inPlace=True)
        score.insert(0, part.makeNotation())
    return score


def fret_positions(pitches: Sequence[int]) -> list[tuple[int, int]]:
    """(string, fret) per chord note, lowest frets first, one note per string.

    Pitches outside the instrument are moved by octaves. A note that finds no free
    string keeps its best position even though the string is then shared.
    """
    used: set[int] = set()
    result = []
    for pitch in pitches:
        while pitch < BASS_TUNING[-1]:
            pitch += 12
        while pitch > BASS_TUNING[0] + MAX_FRET:
            pitch -= 12
        options = [(pitch - open_pitch, number) for number, open_pitch in enumerate(BASS_TUNING, 1) if 0 <= pitch - open_pitch <= MAX_FRET]
        fret, string = min([o for o in options if o[1] not in used] or options)
        used.add(string)
        result.append((string, fret))
    return result


def add_bass_tab(musicxml: Path, part_name: str = "bass") -> None:
    """Add tuning and string/fret data so viewers can draw tablature (music21 cannot)."""
    tree = ET.parse(musicxml)
    root = tree.getroot()
    ids = {p.get("id") for p in root.iter("score-part") if p.findtext("part-name") == part_name}
    steps = {"C": 0, "D": 2, "E": 4, "F": 5, "G": 7, "A": 9, "B": 11}
    for part in root.findall("part"):
        if part.get("id") not in ids:
            continue
        attributes = part.find("measure/attributes")
        details = ET.Element("staff-details")
        ET.SubElement(details, "staff-lines").text = "4"
        for line, open_pitch in enumerate(reversed(BASS_TUNING), 1):
            tuning = ET.SubElement(details, "staff-tuning", line=str(line))
            ET.SubElement(tuning, "tuning-step").text = "CCDDEFFGGAAB"[open_pitch % 12]
            ET.SubElement(tuning, "tuning-octave").text = str(open_pitch // 12 - 1)
        attributes.append(details)
        chords: list[list[ET.Element]] = []
        for note in part.iter("note"):
            if note.find("pitch") is None:
                continue
            if note.find("chord") is None or not chords:
                chords.append([])
            chords[-1].append(note)
        for chord in chords:
            pitches = [
                12 * (int(n.findtext("pitch/octave")) + 1) + steps[n.findtext("pitch/step")] + int(float(n.findtext("pitch/alter") or 0))
                for n in chord
            ]
            for note, (string, fret) in zip(chord, fret_positions(pitches)):
                notations = note.find("notations")
                if notations is None:
                    notations = ET.SubElement(note, "notations")
                technical = ET.SubElement(notations, "technical")
                ET.SubElement(technical, "string").text = str(string)
                ET.SubElement(technical, "fret").text = str(fret)
    tree.write(musicxml, encoding="utf-8", xml_declaration=True)


def export_score(parts: Sequence[tuple[str, Path]], cache_root: Path, tempo: float = 120.0, minimum_free_bytes: int = 256 * 1024**2, beat_anchor: float = 0.0) -> tuple[Path, bool, str]:
    cache_root = cache_root.resolve()
    if not parts or tempo <= 0:
        raise ExportError(EXIT_INVALID_INPUT, "at least one part and a positive tempo are required")
    for _, path in parts:
        if not path.is_file():
            raise ExportError(EXIT_INVALID_INPUT, f"MIDI does not exist: {path}")
    ensure_wsl_ext4(cache_root)
    cache_root.mkdir(parents=True, exist_ok=True)
    ensure_disk_space(cache_root, minimum_free_bytes)
    key = export_cache_key(parts, tempo, beat_anchor)
    target = cache_root / key
    if (target / "metadata.json").is_file() and (target / "score.musicxml").is_file() and (target / "score.mid").is_file():
        return target, True, key
    staging = Path(tempfile.mkdtemp(prefix=f".{key[:12]}-", dir=cache_root))
    try:
        try:
            merged = merge_midi(parts, tempo)
            merged.write(str(staging / "score.mid"))
            build_score(merged, tempo, score_origin(tempo, beat_anchor)).write("musicxml", fp=str(staging / "score.musicxml"))
            add_bass_tab(staging / "score.musicxml")
        except Exception as error:
            raise ExportError(EXIT_EXPORT_FAILED, f"score export failed: {type(error).__name__}: {error}") from error
        (staging / "metadata.json").write_bytes(canonical_json({"cache_key": key, "tempo": tempo, "score_origin_seconds": score_origin(tempo, beat_anchor), "parts": {name: str(path) for name, path in parts}}))
        try:
            os.replace(staging, target)
        except OSError:
            if not (target / "metadata.json").is_file():
                raise
        return target, False, key
    finally:
        shutil.rmtree(staging, ignore_errors=True)


def parse_part(value: str) -> tuple[str, Path]:
    name, separator, path = value.partition("=")
    if not separator or not name or not path:
        raise argparse.ArgumentTypeError("parts must look like NAME=path.mid")
    return name, Path(path).resolve()


def main(argv: Sequence[str] | None = None) -> int:
    interrupt_on_sigterm()
    parser = argparse.ArgumentParser(description="Export clean MIDI parts to MusicXML and MIDI.")
    parser.add_argument("parts", nargs="+", type=parse_part, metavar="NAME=MIDI")
    parser.add_argument("--cache-dir", type=Path, default=Path("work/cache/export"))
    parser.add_argument("--tempo", type=float, default=120.0)
    parser.add_argument("--beat-anchor", type=float, default=0.0, help="seconds at which a bar starts")
    args = parser.parse_args(argv)
    try:
        output, cache_hit, key = export_score(args.parts, args.cache_dir, args.tempo, beat_anchor=args.beat_anchor)
    except ExportError as error:
        print(f"export_score error: {error}", file=sys.stderr)
        return error.code
    print(json.dumps({"output": str(output), "cache_hit": cache_hit, "cache_key": key}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
