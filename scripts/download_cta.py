"""CTA 'L' station entries, daily totals (City of Chicago data portal, 5neh-572f).

Public, no credentials. ~49 MB CSV, 2001 to present.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from scpanel.download import fetch
from scpanel.paths import RAW

URL = "https://data.cityofchicago.org/api/views/5neh-572f/rows.csv?accessType=DOWNLOAD"

if __name__ == "__main__":
    fetch(URL, RAW / "cta" / "cta_L_daily_entries.csv")
    print("ok")
