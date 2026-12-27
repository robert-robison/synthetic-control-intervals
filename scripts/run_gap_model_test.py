"""Which model describes the out-of-sample gap: local level, or long memory?

An earlier pass fit the long-memory parameter d by regressing log(variance
ratio) on log(k) and then reported that it fit the variance-ratio curve, while
holding the local level model to a genuine prediction test. That comparison was
rigged. R^2 = 0.999 on six points with one free parameter is not evidence.

Here each model's parameter is estimated from a statistic that is NOT the
variance-ratio curve, and then used to predict it:

  local level  q from rho1 of the differenced gap, since rho1 = -1/(q+2)
  long memory  d by Geweke-Porter-Hudak periodogram regression

Both predictions are simulated at the true series length (118), not taken from
an asymptotic formula, so finite-sample behaviour is handled the same way for
both.

Caveat worth keeping: GPH on 118 points uses ~10 Fourier frequencies and is
noisy, and it is known to be biased upward in small samples. Long memory wins
this test on all three panels, but it still over-predicts persistence on
Favorita and M5. Neither model is correct; one is much closer.

    uv run python scripts/run_gap_model_test.py
"""
import numpy as np, sys
sys.path.insert(0, "src")
from scpanel.estimators.nnls import SimplexSC
from scpanel.panels import load_panel
from scpanel.placebo import _eligible

KS = np.array([1,2,4,7,14,28]); N_FIT, N_OOS = 90, 118
rng = np.random.default_rng(20260904)

def vr_curve(x):
    v = x.var(ddof=1); out=[]
    for k in KS:
        nb = x.size//k
        m = x[:nb*k].reshape(nb,k).mean(axis=1)
        out.append(k*m.var(ddof=1)/v if v>0 and nb>=2 else np.nan)
    return np.array(out)

def gph_d(x, m=None):
    """Geweke-Porter-Hudak: regress log periodogram on log(4 sin^2(lam/2))."""
    n = x.size; m = m or int(n**0.5)
    fx = np.fft.fft(x - x.mean())
    I = (np.abs(fx)**2)/(2*np.pi*n)
    j = np.arange(1, m+1); lam = 2*np.pi*j/n
    X = -np.log(4*np.sin(lam/2)**2)
    y = np.log(I[j])
    return float(np.polyfit(X, y, 1)[0])

def sim_arfima(d, n, rng):
    L = 4*n
    j = np.arange(L); psi = np.ones(L)
    for i in range(1, L): psi[i] = psi[i-1]*(i-1+d)/i
    e = rng.normal(0,1,L+n)
    return np.convolve(e, psi)[L:L+n]

def sim_ll(q, n, rng):
    return np.cumsum(rng.normal(0,np.sqrt(q),n)) + rng.normal(0,1,n)

for panel in ["favorita","m5","eia930"]:
    P = load_panel(panel); y = P.values; T = y.shape[0]; W = N_FIT+N_OOS
    gaps=[]
    for _ in range(200):
        s = int(rng.integers(0, T-W+1)); b = y[s:s+W]
        ok = np.flatnonzero(_eligible(b))
        if ok.size < 3: continue
        ti = rng.choice(ok,1); pool=np.setdiff1d(ok,ti)
        di = rng.choice(pool, size=int(min(30,pool.size)), replace=False)
        lg=np.log(b); tr=lg[:,ti[0]]; dn=lg[:,di]
        f=SimplexSC().fit(tr[:N_FIT],dn[:N_FIT],tr[N_FIT:],dn[N_FIT:])
        gaps.append(tr[N_FIT:] - dn[N_FIT:]@f.weights)
    G = np.array(gaps)
    obs = np.nanmean([vr_curve(g) for g in G], axis=0)
    rho1 = np.nanmean([np.corrcoef(np.diff(g)[1:], np.diff(g)[:-1])[0,1] for g in G])
    d_hat = float(np.nanmean([gph_d(g) for g in G]))
    q_hat = -1/rho1 - 2
    r2 = lambda rng2, f, p: np.mean([vr_curve(f(p, N_OOS, rng2)) for _ in range(4000)], axis=0)
    pred_ll = r2(np.random.default_rng(1), sim_ll, q_hat)
    pred_lm = r2(np.random.default_rng(2), sim_arfima, d_hat)
    print(f"\n=== {panel} ===  rho1(dgap)={rho1:+.3f} -> q={q_hat:.3f}   GPH d={d_hat:+.3f}")
    print(f"{'k':>12}" + "".join(f"{k:>8}" for k in KS))
    print(f"{'observed':>12}" + "".join(f"{v:8.2f}" for v in obs))
    print(f"{'local level':>12}" + "".join(f"{v:8.2f}" for v in pred_ll))
    print(f"{'long memory':>12}" + "".join(f"{v:8.2f}" for v in pred_lm))
    for nm, pr in (("local level",pred_ll),("long memory",pred_lm)):
        print(f"   {nm:<12} mean |log ratio| vs observed: "
              f"{np.mean(np.abs(np.log(pr/obs))):.3f}")
