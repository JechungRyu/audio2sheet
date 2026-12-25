# Phase 3: pluggable transcription

`backend.transcribe` reads a Phase 2 separation cache directory and processes
stems strictly in sequence. Every inference is a subprocess. It writes engine-
specific `raw_<stem>_<engine>.mid` files and JSON metadata under
`work/cache/transcription/`.

```bash
uv run python tools/measure_command.py -- \
  uv run python -m backend.transcribe \
    work/cache/separation/03b33c653ec55fc91534b9e4017482c600a3c65095a26b962e3776d70ea7a11b \
    --engine basic_pitch --device cuda --stems bass
```

Use `--engine auto` to request Transkun for `piano` or `keys` stem names. If
Transkun is unavailable, exits non-zero, or OOMs (after its CPU retry), the
same stem is retried with Basic Pitch. Basic Pitch itself retries once on CPU
after any CUDA worker failure. MuScriptor and YourMT3+ are registered experimental engines;
run them only on 30–60 second benchmark clips after separately provisioning
their model weights.

Run the identical command again to verify `cache_hit: true`.

Postprocess never changes the raw artifact:

```bash
uv run python -m backend.postprocess \
  work/cache/transcription/68faf63962598b07429d583e2fccbf3b764044b0b04558792ccd19f78654fae9/raw_bass_basic_pitch.mid \
  --minimum-note-ms 80 --minimum-velocity 20 --grid 1/16
```
