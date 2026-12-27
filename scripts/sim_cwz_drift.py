"""The CWZ t-test applied to a known gap with a growing share of drift.

Weights are held fixed, so only the time structure of the gap can matter: the
gap is a random walk plus white noise, scaled so that `share` of the variance
of a 28-day mean change comes from the walk. With pure noise the test is exact;
as drift takes over it settles slightly liberal, because the post-period lies
beyond the held-out pre-period blocks (extrapolation), and the K = 3 correction
factor was derived for noise.

    uv run python scripts/sim_cwz_drift.py
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from scpanel.paths import RESULTS  # noqa: E402

T0, T1, K, N = 180, 28, 3, 20_000
r = min(T0 // K, T1)
blocks = [np.arange(T0 - r * K + k * r, T0 - r * K + (k + 1) * r) for k in range(K)]
q = stats.t.ppf(0.975, K - 1)
rng = np.random.default_rng(1)
rows = []
for share in [0.0, 0.25, 0.5, 0.75, 0.9, 1.0]:
    rej = 0
    for _ in range(N):
        walk = np.cumsum(rng.normal(0, 1, T0 + T1))
        noise = rng.normal(0, 1, T0 + T1)
        g = np.sqrt(share) * walk / np.sqrt(T1) * 2 + np.sqrt(1 - share) * noise * 3
        post = g[T0:].mean()
        tau = np.array([post - g[b].mean() for b in blocks])
        se = np.sqrt(1 + K * r / T1) * tau.std(ddof=1) / np.sqrt(K)
        rej += abs(tau.mean() / se) > q
    rows.append({"drift_share": share, "fpr": rej / N, "n": N})
    print(f"drift share {share:4.2f}: FPR {100 * rej / N:5.1f}%")
pd.DataFrame(rows).to_csv(RESULTS / "cwz_drift_sim.csv", index=False)
