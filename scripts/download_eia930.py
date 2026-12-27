"""EIA-930 raw hourly BA operations via PUDL (Zenodo 16262491, public domain).

Only the 2016-2019 clean window is fetched (~8 files, ~140 MB).
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from scpanel.download import zenodo

RECORD = "16262491"
YEARS = (2016, 2017, 2018, 2019)

if __name__ == "__main__":
    for y in YEARS:
        for h in ("half1", "half2"):
            zenodo(RECORD, f"eia930-{y}{h}.zip", "eia930")
    print("ok")
