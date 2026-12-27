"""Download helpers. Raw data lands in data/raw/ and is never committed."""
from __future__ import annotations

import hashlib
import urllib.request
from pathlib import Path

from scpanel.paths import RAW, ensure_dirs

ZENODO_FILE = "https://zenodo.org/records/{record}/files/{name}?download=1"


def fetch(url: str, dest: Path, expect_bytes: int | None = None) -> Path:
    ensure_dirs()
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size > 0:
        if expect_bytes is None or dest.stat().st_size == expect_bytes:
            print(f"  cached {dest.name} ({dest.stat().st_size/1e6:.1f} MB)")
            return dest
    print(f"  fetching {dest.name} ...")
    tmp = dest.with_suffix(dest.suffix + ".part")
    with urllib.request.urlopen(url, timeout=600) as r, open(tmp, "wb") as f:
        while chunk := r.read(1 << 20):
            f.write(chunk)
    tmp.replace(dest)
    print(f"  got {dest.name} ({dest.stat().st_size/1e6:.1f} MB)")
    return dest


def zenodo(record: str, name: str, subdir: str) -> Path:
    return fetch(ZENODO_FILE.format(record=record, name=name), RAW / subdir / name)


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(1 << 20):
            h.update(chunk)
    return h.hexdigest()
