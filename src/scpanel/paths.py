"""Filesystem layout. Data is never committed; see .gitignore."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data"
RAW = DATA / "raw"
PANELS = DATA / "panels"
RESULTS = ROOT / "results"


def ensure_dirs() -> None:
    for d in (RAW, PANELS, RESULTS):
        d.mkdir(parents=True, exist_ok=True)
