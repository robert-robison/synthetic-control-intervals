"""M5 Walmart (Zenodo 12636070, CC BY 4.0). ~48 MB zip."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from scpanel.download import zenodo

RECORD = "12636070"

if __name__ == "__main__":
    p = zenodo(RECORD, "m5-forecasting-accuracy.zip", "m5")
    print(f"ok: {p}")
