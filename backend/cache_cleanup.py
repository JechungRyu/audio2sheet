"""Size-capped LRU cleanup of the recomputable stage cache.

Only ``<cache>/<stage>/<64 hex chars>`` directories and abandoned staging
directories are ever deleted. Job folders are never touched.
"""
from __future__ import annotations

import argparse
import json
import re
import shutil
import time
from pathlib import Path
from typing import Sequence

DEFAULT_LIMIT_BYTES = 10 * 1024**3
# Entries used this recently may belong to a job that is running right now.
MINIMUM_AGE_SECONDS = 10 * 60
ABANDONED_STAGING_SECONDS = 24 * 3600
ENTRY_NAME = re.compile(r"[0-9a-f]{64}")
STAGING_NAME = re.compile(r"\.[0-9a-f]{12}-.+")


def directory_size(path: Path) -> int:
    return sum(item.lstat().st_size for item in path.rglob("*") if item.is_file() and not item.is_symlink())


def prune(cache_root: Path, limit_bytes: int = DEFAULT_LIMIT_BYTES, dry_run: bool = False,
          minimum_age_seconds: float = MINIMUM_AGE_SECONDS) -> dict:
    """Delete the least recently used entries until the cache fits ``limit_bytes``."""
    now = time.time()
    entries: list[tuple[float, int, Path]] = []
    removed: list[Path] = []
    for stage in (p for p in cache_root.glob("*") if p.is_dir() and not p.is_symlink()):
        for path in stage.iterdir():
            if not path.is_dir() or path.is_symlink():
                continue
            age = now - path.stat().st_mtime
            if STAGING_NAME.fullmatch(path.name) and age > ABANDONED_STAGING_SECONDS:
                removed.append(path)
            elif ENTRY_NAME.fullmatch(path.name):
                entries.append((path.stat().st_mtime, directory_size(path), path))
    total = before = sum(size for _, size, _ in entries)
    for used, size, path in sorted(entries):
        if total <= limit_bytes:
            break
        if now - used < minimum_age_seconds:
            continue
        removed.append(path)
        total -= size
    if not dry_run:
        for path in removed:
            shutil.rmtree(path, ignore_errors=True)
    return {"before_bytes": before, "after_bytes": total, "limit_bytes": limit_bytes, "dry_run": dry_run,
            "removed": [str(path.relative_to(cache_root)) for path in removed]}


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Delete least recently used cache entries above a size cap.")
    parser.add_argument("--cache-dir", type=Path, default=Path("work/cache"))
    parser.add_argument("--limit-gib", type=float, default=DEFAULT_LIMIT_BYTES / 1024**3)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)
    if args.limit_gib < 0:
        parser.error("limit must not be negative")
    print(json.dumps(prune(args.cache_dir.resolve(), int(args.limit_gib * 1024**3), args.dry_run), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
