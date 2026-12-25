import sys
import threading
import time
from pathlib import Path

import pretty_midi
import pytest
from fastapi.testclient import TestClient

from backend.export_score import export_score, fret_positions
from backend.main import create_app
from backend.runner import EXIT_CANCELLED, EXIT_TIMEOUT, RunContext, StageError, run_stage


def client(tmp_path: Path, **options) -> TestClient:
    return TestClient(create_app(tmp_path, start_worker=False, **options), base_url="http://127.0.0.1")


def upload(api: TestClient, name: str = "song.mp3", data: dict | None = None, headers: dict | None = None):
    return api.post("/jobs", files={"file": (name, b"audio")}, data=data or {}, headers=headers or {})


def test_submit_poll_and_cancel_queued_job(tmp_path: Path) -> None:
    api = client(tmp_path)
    job = upload(api).json()
    assert api.get(f"/jobs/{job['id']}").json()["status"] == "queued"
    assert api.post(f"/jobs/{job['id']}/cancel").json()["status"] == "cancelled"
    assert api.get(f"/jobs/{job['id']}/artifacts/job.json").status_code == 404
    assert api.get("/jobs/missing").status_code == 404


def test_invalid_uploads_leave_no_job_behind(tmp_path: Path) -> None:
    api = client(tmp_path, max_upload_bytes=3)
    assert upload(api).status_code == 413
    assert upload(api, name="list.m3u8").status_code == 415
    assert upload(api, data={"stems": "../x"}).status_code == 422
    assert upload(api, data={"grid": "1/3"}).status_code == 422
    assert not list((tmp_path / "jobs").iterdir())


def test_only_loopback_origins_and_hosts_are_accepted(tmp_path: Path) -> None:
    api = client(tmp_path)
    assert upload(api, headers={"origin": "https://evil.example"}).status_code == 403
    assert upload(api, headers={"origin": "http://localhost:5173"}).status_code == 202
    assert api.get("/health", headers={"host": "evil.example"}).status_code == 400


def context(tmp_path: Path) -> RunContext:
    return RunContext(tmp_path / "job", tmp_path, threading.Event(), lambda changes: None)


STAGE = """
import pathlib, shutil, sys, tempfile, time
from backend.audio_prep import interrupt_on_sigterm
interrupt_on_sigterm()
staging = tempfile.mkdtemp(prefix=".x-", dir=sys.argv[1])
try:
    time.sleep(60)
finally:
    pathlib.Path(sys.argv[1], "cleaned").touch()
    shutil.rmtree(staging)
"""


@pytest.mark.parametrize("cancel", [True, False])
def test_cancel_and_timeout_stop_stage_and_clean_up(tmp_path: Path, cancel: bool) -> None:
    run = context(tmp_path)
    if cancel:
        threading.Timer(3, run.cancel.set).start()
    started = time.monotonic()
    with pytest.raises(StageError) as raised:
        run_stage(run, "separate", [sys.executable, "-c", STAGE, str(tmp_path)], tmp_path, timeout=60 if cancel else 3)
    assert raised.value.code == (EXIT_CANCELLED if cancel else EXIT_TIMEOUT)
    assert time.monotonic() - started < 20
    assert (tmp_path / "cleaned").exists()
    assert not list(tmp_path.glob(".x-*"))


def test_export_writes_readable_score_and_caches(tmp_path: Path) -> None:
    from music21 import converter

    midi = pretty_midi.PrettyMIDI()
    part = pretty_midi.Instrument(program=4)
    # Overlapping, off-grid notes spanning a bar line.
    for pitch, start, end in ((40, 0.01, 0.73), (47, 0.02, 0.4), (43, 0.5, 2.9), (45, 3.33, 3.34)):
        part.notes.append(pretty_midi.Note(100, pitch, start, end))
    midi.instruments.append(part)
    source = tmp_path / "clean_bass.mid"
    midi.write(str(source))
    output, hit, _ = export_score([("bass", source)], tmp_path / "cache")
    assert not hit
    assert len(converter.parse(output / "score.musicxml").parts) == 1
    assert pretty_midi.PrettyMIDI(str(output / "score.mid")).instruments[0].program == 33
    assert export_score([("bass", source)], tmp_path / "cache")[1]


def finished_job(api: TestClient, tmp_path: Path) -> str:
    import json

    job_id = upload(api).json()["id"]
    api.post(f"/jobs/{job_id}/cancel")
    artifacts = tmp_path / "jobs" / job_id / "artifacts"
    artifacts.mkdir()
    stems = [{"stem": "bass", "raw_midi": "raw_bass_basic_pitch.mid"}]
    (artifacts / "manifest.json").write_text(json.dumps({"stems": stems, "source": {"separation_dir": "x", "stems": stems}}))
    return job_id


def test_reprocess_requeues_with_new_parameters(tmp_path: Path) -> None:
    api = client(tmp_path)
    fresh = upload(api).json()["id"]
    assert api.post(f"/jobs/{fresh}/reprocess").status_code == 409  # still queued
    job_id = finished_job(api, tmp_path)
    assert api.post(f"/jobs/{job_id}/reprocess", data={"stems": "vocals"}).status_code == 409
    job = api.post(f"/jobs/{job_id}/reprocess", data={"grid": "1/8", "tempo": "90"}).json()
    assert (job["status"], job["mode"], job["params"]["grid"], job["params"]["tempo"], job["params"]["stems"]) == ("queued", "reprocess", "1/8", 90, ["bass"])


def test_viewer_is_served_with_offline_policy(tmp_path: Path) -> None:
    response = client(tmp_path).get("/")
    assert response.status_code == 200 and "audio2sheet" in response.text
    assert "default-src 'self'" in response.headers["content-security-policy"]


def test_bass_tablature_positions_and_xml(tmp_path: Path) -> None:
    import xml.etree.ElementTree as ET

    assert fret_positions([28, 43]) == [(4, 0), (1, 0)]
    assert fret_positions([16]) == [(4, 0)]  # below the instrument: moved up an octave
    midi = pretty_midi.PrettyMIDI()
    part = pretty_midi.Instrument(program=33)
    part.notes += [pretty_midi.Note(100, 40, 0, 0.5), pretty_midi.Note(100, 47, 0, 0.5)]
    midi.instruments.append(part)
    midi.write(str(tmp_path / "bass.mid"))
    output = export_score([("bass", tmp_path / "bass.mid")], tmp_path / "cache")[0]
    root = ET.parse(output / "score.musicxml").getroot()
    assert len(root.findall(".//staff-tuning")) == 4
    assert root.findtext(".//clef/clef-octave-change") == "-1"
    strings = [note.findtext("notations/technical/string") for note in root.iter("note") if note.find("pitch") is not None]
    assert len(strings) == 2 and len(set(strings)) == 2
