# Phase 2: Demucs separation and cache

`backend.separate` always runs Demucs in a child process. It does not allow
model download at processing time: supply a previously provisioned local model
repository with `--model-repo`. Cache data and all intermediate output remain
under `work/` on the WSL ext4 filesystem.

## Production validation

After placing the required Demucs weights and repository metadata in
`work/models/demucs/`, run this from the project directory:

```bash
uv run python tools/measure_command.py -- \
  uv run python -m backend.separate path/to/song.wav \
    --model htdemucs --model-repo work/models/demucs \
    --segment 7 --overlap 0.15 --stems vocals,drums,bass,other
```

Run the identical command again. The first JSON response must have
`cache_hit: false`; the second must have `cache_hit: true` and must not start a
Demucs worker. Record the JSON emitted by `measure_command.py` for peak RSS and
GPU memory. On the GTX 1650, start with segment 7, overlap 0.15, shifts 0.

For an intentional CPU-only offline smoke test that needs no model files:

```bash
uv run python -m backend.separate work/fixtures/tone.mp3 \
  --model demucs_unittest --device cpu --stems drums,bass \
  --cache-dir work/cache/separation-smoke
```

`CUDA out of memory` causes one CPU retry by default. Other worker failures are
reported with a non-zero error code and their partial cache directory is deleted.
