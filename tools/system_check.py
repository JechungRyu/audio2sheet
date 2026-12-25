"""Report WSL memory, filesystem and NVIDIA state without external services."""
from __future__ import annotations

import argparse
import json
import shutil
import subprocess
from pathlib import Path


def command_output(command: list[str]) -> dict[str, object]:
    if shutil.which(command[0]) is None:
        return {"available": False, "output": None}
    result = subprocess.run(command, text=True, capture_output=True, check=False)
    return {"available": result.returncode == 0, "returncode": result.returncode, "output": (result.stdout or result.stderr).strip()}


def filesystem(path: Path) -> dict[str, object]:
    usage = shutil.disk_usage(path)
    return {"path": str(path.resolve()), "total_bytes": usage.total, "used_bytes": usage.used, "free_bytes": usage.free}


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--json", action="store_true")
    parser.add_argument("--work-dir", type=Path, default=Path("work"))
    args = parser.parse_args()
    payload = {
        "memory": command_output(["free", "-h"]),
        "nvidia_smi": command_output(["nvidia-smi", "--query-gpu=name,driver_version,memory.total,memory.used", "--format=csv,noheader"]),
        "ffmpeg": command_output(["ffmpeg", "-version"]),
        "filesystems": [filesystem(Path("/tmp")), filesystem(args.work_dir)],
    }
    if args.json:
        print(json.dumps(payload, ensure_ascii=False, indent=2))
    else:
        print(json.dumps(payload, ensure_ascii=False, indent=2))
    return 0 if payload["nvidia_smi"]["available"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
