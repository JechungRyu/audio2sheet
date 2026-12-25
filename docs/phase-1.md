# Phase 1: WSL2 bootstrap and validation

Use Python only through the project environment (`uv run ...`). The active WSL
configuration is `%UserProfile%\\.wslconfig`; `.wslconfig.example` is a copy
template and is not read from this repository.

## Reproducible checks

```bash
uv run python tools/system_check.py --json --work-dir work
uv run python -m pytest -q

# Create a 3-minute local MP3 test source; no network access is used.
mkdir -p work/fixtures
ffmpeg -y -f lavfi -i sine=frequency=440:sample_rate=44100 -t 180 -q:a 2 work/fixtures/tone-3min.mp3
uv run python tools/measure_command.py -- \
  uv run python -m backend.audio_prep work/fixtures/tone-3min.mp3 --max-duration 180
uv run python -m backend.audio_prep work/fixtures/tone-3min.mp3 --max-duration 180
```

The first conversion reports `cache_hit: false`; the second must report
`cache_hit: true`. Prepared WAV and cache files are written below `work/`, on
the WSL filesystem. Do not pass a `/mnt/c/...` cache directory.

`measure_command.py` emits elapsed time, peak RSS, and best-effort GPU memory
in JSON. Record its output for the Phase report. The generated fixture is only
for validation and may be removed after the measurement.
