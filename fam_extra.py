"""Round 2: (1) option selling with premium-richness / VIX filters + put spreads,
(2) parameter-free ensemble stock momentum / reversal with a point-in-time size filter,
(3) portfolio combination of strategies chosen on in-sample data only."""
from __future__ import annotations

import gzip
import itertools
import json
import sys

import numpy as np
import pandas as pd

import fam_daily as FD
import fam_options as FO
import ql
import paths

# ------------------------------------------------------------ (1) filters from data we hold
D_NIFTY = pd.read_parquet("data/daily.parquet").query("sym == 'NIFTY-50'").set_index("date").sort_index()
RANGE = ((D_NIFTY.h - D_NIFTY.l) / D_NIFTY.c)


def vix_daily() -> pd.Series:
    j = json.load(open(f"{paths.SBAT}/data/history_ext/NSE_INDIA_VIX.1d.json"))
    a = pd.Series({pd.Timestamp(b["day"]): b["close"] for b in j["bars"]})
    rows = [json.loads(l) for l in gzip.open(f"{paths.SBAT}/data/history/NSE_INDIA-VIX.1m.jsonl.gz", "rt")]
    m = pd.DataFrame(rows)
    m["d"] = pd.to_datetime(m.ts.str[:10])
    b = m.groupby("d").c.last()
    return pd.concat([a[a.index < b.index.min()], b]).sort_index()


VIX = vix_daily()


def masks(sym):
    """Day sets: premium-rich (straddle premium vs trailing realised range) and VIX-regime days, all known at entry."""
    D = FO.data(sym)
    days = sorted(D)
    prem = {}
    for d in days:
        rec = D[d]
        T = 5
        if T not in rec["atm"]:
            continue
        a_ce, a_pe = rec["legs"].get((rec["atm"][T], "CE")), rec["legs"].get((rec["atm"][T], "PE"))
        if a_ce is None or a_pe is None or not np.isfinite(a_ce[0, T] + a_pe[0, T]):
            continue
        prem[pd.Timestamp(d)] = (a_ce[0, T] + a_pe[0, T]) / rec["spot"][T]
    prem = pd.Series(prem).sort_index()
    out = {}
    for n in (5, 10, 20):
        real = RANGE.rolling(n).mean().shift(1).reindex(prem.index)
        ratio = prem / real
        for th in (0.8, 1.0, 1.25):
            out[("vrp", n, th)] = {d.strftime("%Y-%m-%d") for d in ratio.index[ratio > th]}
    v = VIX.reindex(prem.index.union(VIX.index)).ffill().shift(1).reindex(prem.index)
    for n in (60, 120):
        pct = v.rolling(n, min_periods=n // 2).apply(lambda x: (x[-1] >= x).mean(), raw=True)
        for lo, hi, tag in ((0.5, 1.01, "high"), (0.0, 0.5, "low"), (0.25, 0.75, "mid")):
            out[("vix", n, tag)] = {d.strftime("%Y-%m-%d") for d in pct.index[(pct >= lo) & (pct < hi)]}
    out[("none",)] = None
    return out


def fam_filtered_premium(sym="nifty"):
    M = masks(sym)
    keys = list(M)
    runs, trades = {}, {}
    for key, T, kind in itertools.product(keys, [5, 15], ["straddle_sl40", "strangle1_sl60", "ironfly3_sl60"]):
        mask = M[key]
        if kind == "straddle_sl40":
            r, t = FO.run_short(sym, T, 0.4, "all", "independent", mask=mask)
        elif kind == "strangle1_sl60":
            r, t = FO.run_short(sym, T, 0.6, "all", "independent", k=0.01, mask=mask)
        else:
            r, t = FO.run_short(sym, T, 0.6, "all", "independent", wing=0.03, mask=mask)
        p = (key, T, kind)
        runs[p], trades[p] = r, int(t * (r.index >= FO.SP.oos_start).mean())
    return ql.evaluate_family(f"filtered_premium_{sym}", runs, FO.SP, oos_trades=trades)


def fam_put_spread(sym="nifty"):
    axes = [[5, 15, 45], [0.4, 0.7, None], ["all", "non_expiry"], [(0.0, 0.01), (0.0, 0.02), (0.01, 0.02), (0.01, 0.03), (0.02, 0.03)]]
    runs, trades = {}, {}
    for T, sl, dm, (a, b) in itertools.product(*axes):
        r, t = FO.run_put_spread(sym, T, sl, dm, a, b)
        p = (T, sl, dm, (a, b))
        runs[p], trades[p] = r, int(t * (r.index >= FO.SP.oos_start).mean())
    return ql.evaluate_family(f"put_spread_{sym}", runs, FO.SP, neighbours=ql.neighbours_grid(axes), oos_trades=trades)


# ------------------------------------------------------------ (2) ensembles, no parameter picking
LIQ = (FD.Cs * pd.read_parquet("data/daily.parquet").pivot(index="date", columns="sym", values="v").reindex(FD.Cs.index)[FD.STK]).rolling(126, min_periods=60).median()


def ens_score(lookbacks, skip=21):
    ranks = [((FD.Cs.shift(skip) / FD.Cs.shift(L) - 1).where(FD.alive)).rank(axis=1, pct=True) for L in lookbacks]
    return sum(ranks) / len(ranks)


def fam_ens_momentum():
    score = ens_score([63, 126, 189, 252])
    runs = {}
    for n, liq_top, flt in itertools.product([5, 10, 20], [40, 70, 0], ["none", "trend"]):
        sc = score.copy()
        if liq_top:
            sc = sc.where(LIQ.rank(axis=1, ascending=False) <= liq_top)
        W = FD.topn_weights(sc, n, FD.MES, FD.nifty_trend if flt == "trend" else None)
        runs[(n, liq_top, flt)] = FD.run_weights(W)
    return ql.evaluate_family("ensemble_momentum", runs, FD.SP, bench=FD._bench(), min_oos_obs=200)


def fam_ens_reversal():
    runs = {}
    ret = {L: (FD.Cs / FD.Cs.shift(L) - 1).where(FD.alive) for L in (3, 5, 10)}
    score = sum(r.rank(axis=1, pct=True) for r in ret.values()) / 3
    idx = FD.Cs.index
    for n, liq_top, hold in itertools.product([5, 10, 20], [40, 70, 0], [5, 10]):
        sc = score.copy()
        if liq_top:
            sc = sc.where(LIQ.rank(axis=1, ascending=False) <= liq_top)
        W = FD.topn_weights(sc, n, set(idx[::hold]), ascending=True)
        runs[(n, liq_top, hold)] = FD.run_weights(W)
    return ql.evaluate_family("ensemble_reversal", runs, FD.SP, bench=FD._bench(), min_oos_obs=200)


def fam_ens_lowvol_momentum():
    """Low-volatility stocks ranked by momentum: a classic two-factor combination."""
    ret = FD.Cs.pct_change()
    vol = ret.rolling(120, min_periods=96).std().where(FD.alive).rank(axis=1, pct=True)
    mom = ens_score([126, 252])
    runs = {}
    for n, w, flt in itertools.product([5, 10, 20], [0.3, 0.5, 0.7], ["none", "trend"]):
        sc = w * (1 - vol) + (1 - w) * mom
        W = FD.topn_weights(sc, n, FD.MES, FD.nifty_trend if flt == "trend" else None)
        runs[(n, w, flt)] = FD.run_weights(W)
    return ql.evaluate_family("lowvol_momentum", runs, FD.SP, bench=FD._bench(), min_oos_obs=200)


# ------------------------------------------------------------ (3) combination chosen on IS only
def fam_combination():
    import os
    names = [f[:-8] for f in os.listdir("results/returns") if f.endswith(".parquet") and not f.startswith("combo")]
    R = {}
    for n in names:
        r = pd.read_parquet(f"results/returns/{n}.parquet")["r"]
        r.index = pd.to_datetime(r.index)
        R[n] = r
    cut = pd.Timestamp("2024-06-30")
    oos0 = "2024-07-01"
    is_sr = {n: ql.metrics(r[(r.index <= cut) & (r.index >= pd.Timestamp("2021-06-01"))])["sharpe"] for n, r in R.items()}
    runs = {}
    for thr, wmode in itertools.product([0.5, 0.8, 1.0, 1.3], ["equal", "invvol"]):
        sel = [n for n, s in is_sr.items() if np.isfinite(s) and s >= thr]
        if len(sel) < 2:
            continue
        df = pd.concat({n: R[n] for n in sel}, axis=1).fillna(0.0)
        df = df[df.index >= pd.Timestamp("2021-06-01")]
        if wmode == "equal":
            w = pd.Series(1 / len(sel), index=sel)
        else:
            v = df[df.index <= cut].std()
            w = (1 / v) / (1 / v).sum()
        runs[(thr, wmode, ",".join(sel))] = (df * w).sum(axis=1)
    sp = ql.Split(is_end="2024-06-30", oos_start=oos0)
    out = ql.evaluate_family("combination_is_selected", runs, sp, min_oos_obs=200)
    out["is_sharpes"] = {k: float(v) for k, v in is_sr.items()}
    return out


if __name__ == "__main__":
    fams = [lambda: fam_filtered_premium("nifty"), lambda: fam_filtered_premium("banknifty"), lambda: fam_put_spread("nifty"),
            lambda: fam_put_spread("banknifty"), fam_ens_momentum, fam_ens_reversal, fam_ens_lowvol_momentum]
    for f in fams:
        print(ql.show(f()), flush=True)
