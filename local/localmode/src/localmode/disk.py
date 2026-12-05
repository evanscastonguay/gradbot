"""Disk usage of a directory tree (allocated blocks, like `du`)."""

from __future__ import annotations

import os
from pathlib import Path


def tree_size(root: Path) -> int:
    """Bytes allocated under `root`; hard links counted once, symlinks not
    followed (the Hugging Face cache symlinks snapshots to blobs)."""
    seen: set[tuple[int, int]] = set()
    total = 0
    for dirpath, _dirs, files in os.walk(root):
        for name in files:
            try:
                st = os.lstat(os.path.join(dirpath, name))
            except OSError:
                continue
            key = (st.st_dev, st.st_ino)
            if key in seen:
                continue
            seen.add(key)
            total += st.st_blocks * 512
    return total


def human(n: float) -> str:
    for unit in ("B", "KB", "MB", "GB"):
        if n < 1024 or unit == "GB":
            return f"{n:.0f} {unit}" if unit == "B" else f"{n:.1f} {unit}"
        n /= 1024
    raise AssertionError("unreachable")
