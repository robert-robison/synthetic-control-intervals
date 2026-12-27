"""Rossmann store sales (Kaggle competition: rossmann-store-sales).

Competition data, so it needs Kaggle credentials (see download_favorita.py) and
the competition rules accepted once in a browser -- valid credentials still get
403 until then:
    https://www.kaggle.com/competitions/rossmann-store-sales/rules
"""
import subprocess
import sys
import zipfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from scpanel.paths import RAW, ensure_dirs

COMP = "rossmann-store-sales"

if __name__ == "__main__":
    ensure_dirs()
    dest = RAW / "rossmann"
    dest.mkdir(parents=True, exist_ok=True)
    if (dest / "train.csv").exists():
        print(f"ok: already extracted at {dest}")
        raise SystemExit(0)
    kaggle = Path(sys.executable).with_name("kaggle")
    try:
        subprocess.run([str(kaggle), "competitions", "download", "-c", COMP, "-p", str(dest)],
                       check=True)
    except subprocess.CalledProcessError:
        print(__doc__)
        raise SystemExit("kaggle download failed (credentials or rules acceptance)")
    with zipfile.ZipFile(dest / f"{COMP}.zip") as z:
        z.extractall(dest)
    print("ok")
