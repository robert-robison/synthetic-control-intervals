"""Corporacion Favorita store sales (Kaggle: store-sales-time-series-forecasting).

Requires Kaggle credentials, because it is competition data.

  1. uv pip install -e ".[kaggle]"

  2. Get an API token: kaggle.com -> your avatar -> Settings -> API section ->
     "Create New Token". That downloads a kaggle.json containing exactly:

         {"username":"<your kaggle username>","key":"<32-char hex token>"}

     Note "username" is your Kaggle username, not your email address. Install it:

         mkdir -p ~/.kaggle
         mv ~/Downloads/kaggle.json ~/.kaggle/kaggle.json
         chmod 600 ~/.kaggle/kaggle.json

     Equivalently, export KAGGLE_USERNAME and KAGGLE_KEY instead of the file.

  3. Accept the competition rules -- this cannot be done through the API, and
     valid credentials still return 403 until you have:
     https://www.kaggle.com/competitions/store-sales-time-series-forecasting/rules

Then re-run this script.
"""
import subprocess
import sys
import zipfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from scpanel.paths import RAW, ensure_dirs

COMP = "store-sales-time-series-forecasting"

if __name__ == "__main__":
    ensure_dirs()
    dest = RAW / "favorita"
    dest.mkdir(parents=True, exist_ok=True)
    if (dest / "train.csv").exists():
        print(f"ok: already extracted at {dest}")
        raise SystemExit(0)
    cmd = ["kaggle", "competitions", "download", "-c", COMP, "-p", str(dest), "--force"]
    try:
        subprocess.run(cmd, check=True)
    except FileNotFoundError:
        print(__doc__)
        raise SystemExit("kaggle CLI not found")
    except subprocess.CalledProcessError:
        print(__doc__)
        raise SystemExit("kaggle download failed (credentials or rules acceptance)")
    with zipfile.ZipFile(dest / f"{COMP}.zip") as z:
        z.extractall(dest)
    print(f"ok: {dest}")
