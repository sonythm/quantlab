"""Nifty + Gold allocation families from Indian practitioner blogs (dual momentum, per-asset trend, static mix).
Tradable ETFs: NIFTYBEES, GOLDBEES (Yahoo daily, adjusted). Signals to t-1 close, applied at t. Costs 0.15% round trip per switch.
Pre-declared grid, IS to 2022-12-31 / OOS 2023+. NB the OOS window contains a historic gold bull run: read OOS with that in mind."""
import json, itertools, numpy as np, pandas as pd, ql

def load(s):
    r = json.load(open(f"data/gold/{s}.json"))["chart"]["result"][0]
    ts = pd.to_datetime(r["timestamp"], unit="s").tz_localize("UTC").tz_convert("Asia/Kolkata").normalize().tz_localize(None)
    adj = r["indicators"]["adjclose"][0]["adjclose"]
    return pd.Series(adj, index=ts).dropna().groupby(level=0).last()

N, G = load("NIFTYBEES.NS"), load("GOLDBEES.NS")
px = pd.concat([N, G], axis=1, keys=["N", "G"]).dropna()
ret = px.pct_change().fillna(0)
ret = ret.mask(ret.abs() > 0.5, 0.0)   # 2019-12-19/23: a bad print in both ETFs (-90% then +900%), net move ~0
RF = 0.06 / 252
COST = 0.0015

def run(w):                                   # w: target weights (cols N,G; remainder cash) decided at close t
    w = w.shift(1).fillna(0)
    cash = 1 - w.sum(axis=1)
    turn = w.diff().abs().sum(axis=1).fillna(0)
    return (w * ret).sum(axis=1) + cash * RF - turn * COST / 2

def monthly(w):
    me = px.index.to_series().groupby([px.index.year, px.index.month]).max()
    m = w.copy()
    m.loc[~w.index.isin(me.values)] = np.nan
    return m.ffill().fillna(0)

fams = {}
fams["buy&hold NIFTYBEES"] = run(pd.DataFrame({"N": 1.0, "G": 0.0}, index=px.index))
fams["static 50/50 monthly"] = run(monthly(pd.DataFrame({"N": .5, "G": .5}, index=px.index)))
for L in (126, 252):                          # dual momentum: best of the two if its return is positive
    rn, rg = px.N.pct_change(L), px.G.pct_change(L)
    w = pd.DataFrame({"N": ((rn >= rg) & (rn > 0)).astype(float), "G": ((rg > rn) & (rg > 0)).astype(float)}, index=px.index)
    fams[f"dual momentum {L}d"] = run(monthly(w))
for L in (100, 200):                          # per-asset trend filter, half the book each
    w = pd.DataFrame({"N": 0.5 * (px.N > px.N.rolling(L).mean()), "G": 0.5 * (px.G > px.G.rolling(L).mean())}, index=px.index).astype(float)
    fams[f"trend{L} each 50/50"] = run(w)
cut = pd.Timestamp("2022-12-31")
print(px.index.min().date(), px.index.max().date())
print(f"{'variant':24s}| {'IS SR':>6s} {'IS CAGR':>8s} {'IS MDD':>7s} | {'OOS SR':>6s} {'OOS CAGR':>9s} {'OOS MDD':>8s}")
for k, r in fams.items():
    r = r[r.index >= px.index[260]]
    a, b = ql.metrics(r[r.index <= cut]), ql.metrics(r[r.index > cut])
    print(f"{k:24s}| {a['sharpe']:6.2f} {a['cagr']*100:7.1f}% {a['mdd']*100:6.1f}% | {b['sharpe']:6.2f} {b['cagr']*100:8.1f}% {b['mdd']*100:7.1f}%")
