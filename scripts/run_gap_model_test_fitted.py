"""Local level with q ESTIMATED, which is what the model actually does.

run_gap_model_test.py pinned the signal-to-noise ratio q at the value implied
by rho1 of the differenced gap, and concluded the local level model was badly
misspecified. That conclusion was an artefact of the estimator, not of the
model. BayesLocalLevelSC estimates the drift variance from the data; it does
not take it from rho1.

Estimating q by maximum likelihood instead reverses the result on two of three
panels. rho1 is a terrible estimator of q here: the map q = -1/rho1 - 2 blows
up as rho1 approaches -0.5, so a small error in rho1 becomes a 40x error in q
(Favorita: MLE 0.008 against 0.32 from rho1). This is the same pile-up problem
that shows up elsewhere in this project -- 10-20% of windows have q_hat pinned
exactly at zero.

Conclusion after the fix: the local level class is adequate for Favorita and
M5, where it is also calibrated. EIA-930 is the genuine exception; there the
fitted local level still over-predicts persistence (VR(28) 21.9 against 10.2
observed), which is consistent with it being the panel where the model is most
over-conservative at 2.6% against a nominal 5%.

    uv run python scripts/run_gap_model_test_fitted.py [panel ...]
"""
import warnings, sys
import numpy as np
warnings.filterwarnings("ignore")
sys.path.insert(0, "src")
from statsmodels.tsa.statespace.structural import UnobservedComponents
from scpanel.estimators.nnls import SimplexSC
from scpanel.panels import load_panel
from scpanel.placebo import _eligible

KS = np.array([1,2,4,7,14,28]); N_FIT, N_OOS = 90, 118
rng = np.random.default_rng(20260904)

def vr_curve(x):
    v = x.var(ddof=1); out=[]
    for k in KS:
        nb=x.size//k; m=x[:nb*k].reshape(nb,k).mean(axis=1)
        out.append(k*m.var(ddof=1)/v if v>0 and nb>=2 else np.nan)
    return np.array(out)

def fit_q(x):
    """MLE signal-to-noise of a local level model: var(level innov)/var(obs)."""
    try:
        r = UnobservedComponents(x, level="local level").fit(disp=False)
        s_l = r.params[r.param_names.index("sigma2.level")]
        s_i = r.params[r.param_names.index("sigma2.irregular")]
        return s_l/s_i if s_i > 0 else np.inf
    except Exception:
        return np.nan

def sim_ll(q, n, rng):
    return np.cumsum(rng.normal(0,np.sqrt(q),n)) + rng.normal(0,1,n)

PANELS = sys.argv[1:] or ["favorita", "m5", "eia930"]
summary = {}
for panel in PANELS:
    P=load_panel(panel); y=P.values; T=y.shape[0]; W=N_FIT+N_OOS
    gaps=[]
    for _ in range(200):
        s=int(rng.integers(0,T-W+1)); b=y[s:s+W]
        ok=np.flatnonzero(_eligible(b))
        if ok.size<3: continue
        ti=rng.choice(ok,1); pool=np.setdiff1d(ok,ti)
        di=rng.choice(pool,size=int(min(30,pool.size)),replace=False)
        lg=np.log(b); tr=lg[:,ti[0]]; dn=lg[:,di]
        f=SimplexSC().fit(tr[:N_FIT],dn[:N_FIT],tr[N_FIT:],dn[N_FIT:])
        gaps.append(tr[N_FIT:]-dn[N_FIT:]@f.weights)
    G=np.array(gaps)
    obs=np.nanmean([vr_curve(g) for g in G],axis=0)
    qs=np.array([fit_q(g) for g in G]); qs=qs[np.isfinite(qs)]
    rho1=np.nanmean([np.corrcoef(np.diff(g)[1:],np.diff(g)[:-1])[0,1] for g in G])
    q_rho=-1/rho1-2
    q_med=float(np.median(qs))
    r=np.random.default_rng(3)
    pred_fit=np.mean([vr_curve(sim_ll(q_med,N_OOS,r)) for _ in range(4000)],axis=0)
    r=np.random.default_rng(4)
    pred_rho=np.mean([vr_curve(sim_ll(q_rho,N_OOS,r)) for _ in range(4000)],axis=0)
    print(f"\n=== {panel} ===  MLE q: median {q_med:.4f}  (q pinned from rho1 was {q_rho:.3f})")
    print(f"   share of windows with q_hat pinned at 0: {(qs<1e-6).mean():.0%}")
    print(f"{'k':>14}"+"".join(f"{k:>8}" for k in KS))
    print(f"{'observed':>14}"+"".join(f"{v:8.2f}" for v in obs))
    print(f"{'LL, q fitted':>14}"+"".join(f"{v:8.2f}" for v in pred_fit)
          +f"   err {np.mean(np.abs(np.log(pred_fit/obs))):.3f}")
    print(f"{'LL, q from p1':>14}"+"".join(f"{v:8.2f}" for v in pred_rho)
          +f"   err {np.mean(np.abs(np.log(pred_rho/obs))):.3f}")
    summary[panel] = {
        "mle_q_median": q_med, "q_from_rho1": float(q_rho),
        "pct_windows_q_at_zero": float((qs < 1e-6).mean()),
        "vr_observed": [float(v) for v in obs], "vr_local_level_fitted": [float(v) for v in pred_fit],
        "err_local_level_fitted": float(np.mean(np.abs(np.log(pred_fit / obs)))),
        "err_q_from_rho1": float(np.mean(np.abs(np.log(pred_rho / obs)))),
    }

import json  # noqa: E402
from scpanel.paths import RESULTS  # noqa: E402
(RESULTS / "gap_model_comparison.json").write_text(json.dumps({"ks": [int(k) for k in KS], "panels": summary}, indent=2))
print("wrote results/gap_model_comparison.json")
