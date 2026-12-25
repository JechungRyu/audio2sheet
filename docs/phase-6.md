# Phase 6: stability, benchmark, documentation

## Reproduce

```bash
uv run python -m pytest -q
uv run python -m tools.benchmark_transcription \
  --separation work/cache/separation/<key> --output docs/benchmarks/transcription.json
uv run python -m backend.main --port 8000 &
uv run python -m tools.soak_test <five audio files> --output docs/benchmarks/soak.json
```

One engine on one WAV:

```bash
uv run python -m tools.benchmark_transcription --engines basic_pitch --case mine=clip.wav
```

## Transcription benchmark (2026-12-25, GTX 1650)

Raw results: [benchmarks/transcription.json](benchmarks/transcription.json).
Clips cut from one song at 60 s, plus a synthetic piano clip with known notes.
Peak GPU is whole-device use with a 700–820 MiB desktop baseline. Time includes
process start and model load.

| Case | Notes | Octave outliers | Ghost suspects | Time | Peak RSS | Peak GPU |
| --- | --- | --- | --- | --- | --- | --- |
| synth piano 31 s | 108 | 16.7% | 0.0% | 16.2 s | 1711 MiB | 1274 MiB |
| bass stem 30 s | 56 | 21.4% | 3.6% | 10.8 s | 1622 MiB | 1237 MiB |
| other stem 30 s | 365 | 39.7% | 2.5% | 11.4 s | 1622 MiB | 1163 MiB |
| mix 30 s | 265 | 37.0% | 5.3% | 10.9 s | 1725 MiB | 1252 MiB |
| band mix 60 s | 597 | 36.5% | 3.3% | 11.2 s | 1659 MiB | 1193 MiB |

All rows are Basic Pitch 0.4.0 on CUDA without fallback. Transkun, MuScriptor and
YourMT3+ are recorded as `unavailable`: they are not installed (YourMT3+ has no
working adapter), so **no engine comparison has been made yet**.

Synthetic piano onset accuracy: precision 0.83, recall 1.00, F1 0.91. There are
108 detected notes for 90 true ones, and the 16.7% octave outliers equal those 18
extra notes in number, which points to overtones.

Metric definitions:

- **Octave outliers**: share of notes the bass octave-overlap and spike filters
  would remove. In polyphonic material real octaves count too, so compare engines
  on the same clip; it is not an error rate.
- **Ghost suspects**: share of notes with velocity below 40. Velocity means
  different things in different engines.

## Adoption criteria for an experimental engine

An engine replaces or joins the default only if, on the same clips on the GTX 1650:

1. No CUDA OOM or failed run on any clip up to 60 s.
2. Onset F1 on reference clips is higher than Basic Pitch's, and neither octave
   outliers nor ghost suspects are higher on the stem clips.
3. Time is at most 3× Basic Pitch's, and peak GPU memory stays below 3.5 GiB.

Otherwise it stays behind its explicit `engine=` option. A synthetic clip alone is
not enough for adoption: add hand-checked references of real recordings with
`--case name=clip.wav,reference.mid`.

## Queue soak test

Raw results: [benchmarks/soak.json](benchmarks/soak.json). Five inputs submitted
at once to an empty cache: one full song and four differently cut and encoded
(wav, flac, m4a, ogg) parts of the **same** song. 5/5 succeeded in 336 s, with no
OOM or stalled queue.

| Stage | Longest | Peak RSS | Peak GPU |
| --- | --- | --- | --- |
| audio_prep | 0.5 s | 64 MiB | 915 MiB |
| separate | 27.7 s | 2954 MiB | 1775 MiB |
| transcribe | 44.4 s | 2369 MiB | 1296 MiB |
| tempo | 8.5 s | 663 MiB | 817 MiB |
| postprocess | 0.5 s | 47 MiB | 826 MiB |
| export | 8.1 s | 129 MiB | 965 MiB |

## Cache policy

`backend/cache_cleanup.py` keeps `work/cache` under 10 GiB, evicting the least
recently used entries after each job; a cache hit counts as use. Job folders are
never deleted. Each job now stores its beat analysis, so reprocessing works after
the cache is emptied (checked: 503 MiB removed, then a reprocess succeeded). Jobs
made before this change still need their separation cache to be reprocessed.
