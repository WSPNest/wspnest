"""Avoid stale Docker context transfers after artifact extraction.

Artifact extraction can give different files identical names, sizes and mtimes
across task directories. BuildKit's incremental context transfer can then reuse
old file bytes. Give each regular file a content-derived mtime before Harbor
builds images. Contents, permissions and paths remain unchanged; identical
contents keep identical timestamps and Docker's layer cache remains available.
"""

from __future__ import annotations

import argparse
import hashlib
import os
from pathlib import Path
import stat


_EPOCH_NS = 946684800 * 10**9  # 2000-01-01 UTC
_SPAN_NS = 30 * 365 * 86400 * 10**9


def refresh_context_metadata(root: Path) -> int:
    if not root.is_dir():
        raise ValueError(f"Harbor task directory does not exist: {root}")
    count = 0
    for path in sorted(root.rglob("*")):
        info = path.lstat()
        if not stat.S_ISREG(info.st_mode):
            continue
        digest = hashlib.sha256()
        with path.open("rb") as source:
            for block in iter(lambda: source.read(1024 * 1024), b""):
                digest.update(block)
        timestamp = _EPOCH_NS + int.from_bytes(digest.digest()[:8], "big") % _SPAN_NS
        os.utime(path, ns=(info.st_atime_ns, timestamp), follow_symlinks=False)
        count += 1
    return count


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("harbor_dir", type=Path)
    args = parser.parse_args()
    count = refresh_context_metadata(args.harbor_dir)
    print(f"Refreshed Docker context metadata for {count} regular files")


if __name__ == "__main__":
    main()
