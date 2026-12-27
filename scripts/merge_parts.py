"""Stitch chunked runs (<stem>.part<from>-<to>.csv) back into <stem>.csv.

Refuses to write unless the parts tile [0, n) exactly: no replicate range may be
missing or run twice. A replicate that failed inside a part still has its row
(with NaNs), so tiling is checked on the part ranges, not on the rows.

    uv run python scripts/merge_parts.py results/geolift_favorita_block --n-reps 500
"""
from __future__ import annotations

import argparse
import re
from pathlib import Path

import pandas as pd


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("stem", help="output path without .csv, e.g. results/geolift_m5")
    ap.add_argument("--n-reps", type=int, required=True)
    ap.add_argument("--keep-parts", action="store_true")
    args = ap.parse_args()

    stem = Path(args.stem)
    parts = sorted(stem.parent.glob(f"{stem.name}.part*-*.csv"))
    pat = re.compile(re.escape(stem.name) + r"\.part(\d+)-(\d+)\.csv$")
    ranges = sorted((int(m[1]), int(m[2]), p) for p in parts if (m := pat.search(p.name)))
    if not ranges:
        raise SystemExit(f"no parts for {stem}")
    edge = 0
    for lo, hi, p in ranges:
        if lo != edge:
            raise SystemExit(f"gap or overlap at {edge}: next part {p.name} starts at {lo}")
        edge = hi
    if edge < args.n_reps:
        raise SystemExit(f"parts stop at {edge}, need {args.n_reps}")

    out = pd.concat([pd.read_csv(p) for _, _, p in ranges], ignore_index=True)
    out = out.sort_values("rep").reset_index(drop=True)
    if out["rep"].duplicated().any():
        raise SystemExit("duplicate replicate ids across parts")
    dest = stem.with_suffix(".csv")
    out.to_csv(dest, index=False)
    print(f"wrote {dest}: {len(out)} rows from {len(ranges)} parts")
    if not args.keep_parts:
        for _, _, p in ranges:
            p.unlink()


if __name__ == "__main__":
    main()
