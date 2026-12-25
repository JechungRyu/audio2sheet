# Phase 5: alphaTab viewer and correction loop

## Setup and run

```bash
tools/setup_viewer.sh    # once, needs network: checksum-verified alphaTab 1.9.0
uv run python -m backend.main --port 8000
```

Open <http://127.0.0.1:8000/> in the Windows browser. The API serves the viewer
itself, and a Content-Security-Policy keeps the page from loading anything from
other hosts. The job id is kept in the URL (`#<id>`), so a reload reopens it.

## Using it

1. Choose a file and stems, then **전사 시작**.
2. **원곡** plays the input with a cursor on the score; clicking a note seeks the
   audio. **전사 결과(신스)** plays the visible parts with a synthesizer.
3. Change note filters, quantize, tempo or first downbeat and press **재후처리**.
   Onset/frame thresholds and engine need **전사 시작** again (separation is cached).

**베이스 옥타브 겹침 제거** (`remove_bass_octaves`, on by default): when two bass
notes one or two octaves apart share more than half of the shorter one, the upper
one is dropped, or the lower one if the upper is over 25% louder. Turn it off for
parts that really play octaves together. Raw MIDI is never changed.

The bass part shows 4-string tablature (E A D G, lowest possible frets). It is
derived from pitches, not from how the song was played. Notes outside the
instrument are moved by octaves in the score only; `score.mid` is unchanged.

## API additions

`POST /jobs/{id}/reprocess` takes `stems` (a subset of the transcribed ones),
`tempo`, `tempo_multiplier`, `first_downbeat`, `minimum_note_ms`,
`minimum_velocity`, `grid`, `remove_bass_octaves`. Omitted fields take their defaults (`stems` keeps the
current ones). It runs tempo, postprocess and export on the job's raw MIDI, and
replaces the artifacts only if all of them succeed. `revision` in the job status
increases on each success. Jobs made before Phase 5 return 409.

## Verify

```bash
uv run python -m pytest -q
curl -X POST -F grid=1/16 http://127.0.0.1:8000/jobs/<id>/reprocess
```

Checked in headless Chrome on Windows (GTX 1650, one ~4 minute MP3, separation
already cached): no console errors or non-local requests; cursor time within
about 30 ms of the audio; reprocess to redrawn score in 9–10 s.

| Reprocess stage | Time | Peak RSS |
| --- | --- | --- |
| tempo (cached) | 0.7 s | 39 MiB |
| postprocess (3 stems, cached) | 0.9 s | 5 MiB |
| export | 7.4 s | 130 MiB |

No stage of a reprocess uses the GPU. Browser memory was not measured.
