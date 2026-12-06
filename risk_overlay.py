"""What top traders do that our entry-rule tests did not: RISK MANAGEMENT of the whole book (exposure control).
Overlays on the equal-weight large-cap basket, pre-declared (5 variants, no tuning): trend filter, vol-target, drawdown stop.
Signals use data to t-1, exposure applied at t; switching costs charged. Judged on risk-adjusted terms (Sharpe, max drawdown),
because an overlay's job is to protect, not to out-earn."""
import numpy as np, pandas as pd
import fam_daily as FD, ql

base = FD._bench().copy()                   # equal-weight monthly-rebalanced basket, net of costs
idx = base.index
nifty = FD.NIFTY.reindex(idx).ffill()
rf = 0.06 / 252
def lagged(s): return s.shift(1).fillna(0.0)

def apply(exposure, name):
    e = lagged(exposure).clip(0, 1)
    cost = (e - e.shift(1).fillna(e.iloc[0])).abs() * FD.COST / 2
    return (e * base + (1 - e) * rf - cost).rename(name)

trend200 = (nifty > nifty.rolling(200).mean()).astype(float)
trend100 = (nifty > nifty.rolling(100).mean()).astype(float)
vol = base.rolling(20).std() * np.sqrt(252)
vt = (0.12 / vol).clip(0, 1).fillna(1.0)
eq = (1 + base).cumprod()
dd = eq / eq.cummax() - 1
bm = base.rolling(100).mean()
ddstop = pd.Series(1.0, index=idx); off = False
for d in idx:
    if not off and dd[d] < -0.15: off = True
    elif off and eq[d] > eq.rolling(100).mean()[d] and dd[d] > -0.08: off = False
    ddstop[d] = 0.0 if off else 1.0

runs = {"buy&hold basket": base, "trend200": apply(trend200, "t200"), "trend100": apply(trend100, "t100"),
        "voltarget12": apply(vt, "vt"), "trend200+vt": apply(trend200 * vt, "t200vt"), "ddstop15": apply(ddstop, "dd")}
cut = pd.Timestamp("2022-12-31")
print(f"{'variant':18s} | {'IS Sharpe':>9s} {'IS CAGR':>8s} {'IS MDD':>8s} | {'OOS Sharpe':>10s} {'OOS CAGR':>9s} {'OOS MDD':>8s}")
for k, r in runs.items():
    r = r[r.index >= pd.Timestamp("2017-01-01")]
    a, b = ql.metrics(r[r.index <= cut]), ql.metrics(r[r.index > cut])
    print(f"{k:18s} | {a['sharpe']:9.2f} {a['cagr']*100:7.1f}% {a['mdd']*100:7.1f}% | {b['sharpe']:10.2f} {b['cagr']*100:8.1f}% {b['mdd']*100:7.1f}%")
