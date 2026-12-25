# Phase 4: score export and local FastAPI bridge

## One-time GPU setup (needs network)

```bash
tools/setup_tf_gpu.sh   # about 1.2 GiB into vendor/tf-cuda
```

TensorFlow 2.15 needs cuDNN 8, `ptxas` and `libdevice`. They are kept out of the
venv because PyTorch needs cuDNN 9, and only the Basic Pitch worker sees them.
Without this step Basic Pitch falls back to CPU and records it in `manifest.json`.

## Run

```bash
uv run python -m backend.main --port 8000   # always binds 127.0.0.1
```

One worker thread processes jobs in FIFO order, and every stage is its own
subprocess, so Demucs and the transcription engine never share the GPU.

## API

| Method and path | Purpose |
| --- | --- |
| `GET /health` | liveness |
| `POST /jobs` | multipart `file` plus optional form fields below |
| `GET /jobs/{id}` | status, per-stage time/peak memory, artifact names, error |
| `POST /jobs/{id}/cancel` | cancel a queued or running job |
| `GET /jobs/{id}/artifacts/{name}` | download a listed artifact |

Form fields: `stems` (default `vocals,bass,other`; `drums` is opt-in because
Basic Pitch only produces pitched notes), `engine`, `device`, `trim_silence`,
`max_duration`, `onset_threshold`, `frame_threshold`, `tempo`,
`tempo_multiplier`, `first_downbeat`, `minimum_note_ms`, `minimum_velocity`, `grid`.

## Tempo

Without `tempo`, the `tempo` stage (`backend.tempo`, CPU) beat-tracks the drum
stem, bass stem and full mix, keeps the steadiest one, and refines the beat
position with onset times. The result is in the job's `timing` field: `source`
is the signal used (`manual` or `default` otherwise), `steady: false` means the
beats do not fit one tempo well.

- `tempo_multiplier` (0.5, 1, 2) fixes half/double-time estimates.
- `first_downbeat` (seconds) sets where a bar starts. It is **not** detected:
  by default the first bar line is placed on an arbitrary beat.
- One constant 4/4 tempo is assumed; rubato or tempo changes will drift.

Changing any of these reuses the cached separation and raw transcription.
`score.musicxml` starts at `score_origin_seconds` (manifest, zero or negative)
relative to the audio; `score.mid` keeps the audio's time axis.

Uploads: wav, mp3, flac, m4a, ogg, aac, up to 200 MiB. Requests with a
non-loopback `Origin` or `Host` are rejected. `/docs` is disabled because it
loads assets from a CDN.

## Verify from Windows (PowerShell)

```powershell
curl.exe -F "file=@C:\path\song.mp3" -F "stems=bass,vocals,other" http://127.0.0.1:8000/jobs
curl.exe http://127.0.0.1:8000/jobs/<id>
curl.exe -o score.musicxml http://127.0.0.1:8000/jobs/<id>/artifacts/score.musicxml
```

Tests: `uv run python -m pytest -q`

## Measured (GTX 1650, one ~4 minute MP3, 2026-12-24)

GPU memory is whole-device use, including a ~850 MiB desktop baseline.

| Stage | Time | Peak RSS | Peak GPU |
| --- | --- | --- | --- |
| audio_prep | 0.7 s | 65 MiB | 880 MiB |
| separate (CUDA) | 29.3 s | 2.71 GiB | 1817 MiB |
| transcribe (3 stems, CUDA) | 50.3 s | 2.28 GiB | 1311 MiB |
| tempo (CPU) | 8.7 s | 613 MiB | baseline |
| postprocess (per stem) | 0.5 s | 48 MiB | baseline |
| export | 7 s | 143 MiB | baseline |

That song was estimated at 72.0 BPM; drum onsets then sit a median 5.5 ms from
the sixteenth grid (28 ms with the old fixed 120 BPM). Cancelling during
separation left no worker process and no partial cache directory.

## Guards and storage

Stage timeouts and a 7 GiB RSS limit are set in `backend/runner.py`. Job inputs,
logs and artifacts stay under `work/jobs/<id>/` (cleanup is Phase 6). Jobs that
were unfinished when the server stopped are marked `failed` on restart.

The score uses one rhythmic voice per part on a sixteenth-note grid: notes with
a shared onset form a chord and are cut at the next onset. `score.mid` keeps the
post-processed timing.
