"""Queue several files on a running server at once and record how every job ends.

    uv run python -m tools.soak_test a.wav b.wav c.wav d.wav e.wav
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import httpx

TERMINAL = {"succeeded", "failed", "cancelled"}


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("files", nargs="+", type=Path)
    parser.add_argument("--url", default="http://127.0.0.1:8000")
    parser.add_argument("--timeout", type=float, default=3600)
    parser.add_argument("--output", type=Path, default=Path("work/benchmark/soak.json"))
    args = parser.parse_args()
    started = time.monotonic()
    # trust_env=False: never send loopback traffic through a proxy.
    with httpx.Client(base_url=args.url, timeout=60, trust_env=False) as client:
        ids = []
        for path in args.files:
            with path.open("rb") as source:
                response = client.post("/jobs", files={"file": (path.name, source)})
            response.raise_for_status()
            ids.append(response.json()["id"])
        jobs: dict[str, dict] = {}
        while len(jobs) < len(ids) and time.monotonic() - started < args.timeout:
            for job_id in ids:
                job = client.get(f"/jobs/{job_id}").json()
                if job["status"] in TERMINAL and job_id not in jobs:
                    jobs[job_id] = job
                    print(f"{job['status']}: job {len(jobs)}/{len(ids)} {job['error'] or ''}", flush=True)
            time.sleep(2)
    report = {"elapsed_seconds": round(time.monotonic() - started, 1), "submitted": len(ids),
              "succeeded": sum(j["status"] == "succeeded" for j in jobs.values()),
              "jobs": [{"file": path.name, "status": jobs.get(i, {}).get("status", "unfinished"), "error": jobs.get(i, {}).get("error"),
                        "stages": jobs.get(i, {}).get("stages", [])} for path, i in zip(args.files, ids)]}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"{report['succeeded']}/{report['submitted']} succeeded in {report['elapsed_seconds']}s, wrote {args.output}")
    return 0 if report["succeeded"] == report["submitted"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
