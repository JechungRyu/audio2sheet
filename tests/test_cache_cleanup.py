import os
import time
from pathlib import Path

from backend.cache_cleanup import prune
from backend.runner import mark_used


def entry(root: Path, name: str, age: float) -> Path:
    path = root / "separation" / name
    path.mkdir(parents=True)
    (path / "data").write_bytes(b"x" * 100)
    os.utime(path, (time.time() - age,) * 2)
    return path


def test_prune_removes_least_recently_used_entries_only(tmp_path: Path) -> None:
    oldest, middle = entry(tmp_path, "a" * 64, 9000), entry(tmp_path, "b" * 64, 8000)
    fresh = entry(tmp_path, "c" * 64, 0)
    other = entry(tmp_path, "keep-me", 10**6)
    abandoned = entry(tmp_path, ".aaaaaaaaaaaa-tmp", 10**6)
    assert prune(tmp_path, 250, dry_run=True)["removed"] and oldest.exists() and abandoned.exists()
    prune(tmp_path, 250)
    assert [p.exists() for p in (oldest, middle, fresh, other, abandoned)] == [False, True, True, True, False]
    prune(tmp_path, 0)
    assert not middle.exists() and fresh.exists()  # may be in use by a running job


def test_cache_hits_count_as_use(tmp_path: Path) -> None:
    first, second = entry(tmp_path, "a" * 64, 9000), entry(tmp_path, "b" * 64, 8000)
    mark_used(tmp_path / "separation", {"artifacts": [{"cache_key": first.name}]})
    prune(tmp_path, 100, minimum_age_seconds=0)
    assert first.exists() and not second.exists()
