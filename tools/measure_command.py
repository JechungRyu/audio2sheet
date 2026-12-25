"""Measure peak RSS and best-effort NVIDIA memory for a child command."""
from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import time

import psutil


def gpu_used_mib() -> int | None:
    if shutil.which("nvidia-smi") is None:
        return None
    result = subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"], text=True, capture_output=True, check=False)
    if result.returncode:
        return None
    try:
        return max(int(line.strip()) for line in result.stdout.splitlines() if line.strip())
    except ValueError:
        return None


def main() -> int:
    parser = argparse.ArgumentParser(description="Run a command and emit peak RSS/VRAM JSON.")
    parser.add_argument("--interval", type=float, default=0.2)
    parser.add_argument("command", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    command = args.command[1:] if args.command[:1] == ["--"] else args.command
    if not command:
        parser.error("provide a command after --")
    started = time.monotonic()
    child = subprocess.Popen(command)
    process = psutil.Process(child.pid)
    peak_rss = 0
    peak_gpu = gpu_used_mib()
    while child.poll() is None:
        try:
            processes = [process, *process.children(recursive=True)]
            peak_rss = max(peak_rss, sum(item.memory_info().rss for item in processes if item.is_running()))
        except (psutil.Error, ProcessLookupError):
            pass
        used = gpu_used_mib()
        if used is not None:
            peak_gpu = max(peak_gpu or 0, used)
        time.sleep(args.interval)
    print(json.dumps({"command": command, "exit_code": child.returncode, "elapsed_seconds": round(time.monotonic() - started, 3), "peak_rss_bytes": peak_rss, "peak_gpu_memory_mib": peak_gpu}, ensure_ascii=False))
    return child.returncode


if __name__ == "__main__":
    raise SystemExit(main())
