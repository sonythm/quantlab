"""Discovery scan, stocks: 14 less-common characteristics x 2 universes x 2 rebalance speeds, top-quintile long-only vs
the equal-weight universe, after costs. Statistics: t-stat of the IS active return, Benjamini-Hochberg FDR (10%) across
ALL cells, then OOS confirmation. IS 2017-10..2022-12, OOS 2023-01.. . Output: results/scan_stocks.json"""
import json, numpy as np, pandas as pd
from scipy import stats
import ql, fam_smid as F

IS0, IS1, OOS0 = "2017-10-01", "2022-12-31", "2023-01-01"


def universe_large():
    p = pd.read_parquet("data/daily.parquet")
    piv = lambda c: p.pivot(index="date", columns="sym", values=c).sort_index()
    C, O, V = piv("c"), piv("o"), piv("v")
    stk = [s for s in C.columns if not s.startswith(("NIFTY", "SENSEX", "INDIA"))]
    nifty = C["NIFTY-50"].ffill()
    C, O, V = C[stk], O[stk], V[stk]
    gap = (O / C.shift(1) - 1).fillna(0).clip(-.5, .5); intra = (C / O - 1).fillna(0).clip(-.5, .5)
    cost = pd.Series(ql.COSTS["equity_delivery"], index=stk)
    return dict(name="large", C=C, O=O, V=V, RAW=C, trad=C.notna(), gap=gap, intra=intra, cost=cost, nifty=nifty)


def universe_smid():
    nifty = pd.read_parquet("data/daily.parquet").query("sym=='NIFTY-50'").set_index("date").c.reindex(F.A.index).ffill()
    cost = pd.Series(F.BASE_COST, index=F.A.columns) + F.tagrow.map(F.IMPACT).fillna(0.0025)
    return dict(name="smid", C=F.A, O=F.AO, V=F.V, RAW=F.RAW, trad=F.tradable, gap=F.gap, intra=F.intra, cost=cost, nifty=nifty)


def signals(U):
    C, V, RAW, nf = U["C"], U["V"], U["RAW"], U["nifty"]
    r = C.pct_change(); m = nf.pct_change().reindex(C.index)
    S = {}
    S["low_max21"] = -r.rolling(21).max()                                  # lottery effect: avoid recent big up-days
    beta = r.rolling(126, min_periods=100).cov(m).div(m.rolling(126, min_periods=100).var(), axis=0)
    resid = r.sub(beta.mul(m, axis=0))
    S["low_idio_vol63"] = -resid.rolling(63, min_periods=50).std()
    S["resid_mom126"] = resid.rolling(126, min_periods=100).sum().shift(21) / resid.rolling(126, min_periods=100).std()
    S["low_beta"] = -beta
    S["neg_skew63"] = -r.rolling(63, min_periods=50).skew()
    S["risk_adj_mom252"] = (C.shift(21) / C.shift(252) - 1) / r.rolling(252, min_periods=200).std()
    mr = (C / C.shift(21) - 1)
    S["mom_consistency"] = sum((mr.shift(21 * k) > 0).astype(float) for k in range(1, 12)).where(C.shift(252).notna())   # frog in the pan
    S["vol_trend"] = V.rolling(20).mean() / V.rolling(120).mean()          # rising attention
    S["low_vol_trend"] = -S["vol_trend"]
    S["illiquid_amihud"] = (r.abs() / (RAW * V).replace(0, np.nan)).rolling(63, min_periods=40).mean()
    big = (r.abs() > 2.5 * r.rolling(63, min_periods=40).std().shift(1)) & (V > 2 * V.rolling(63, min_periods=40).mean().shift(1))
    S["event_drift63"] = r.where(big, 0.0).rolling(63).sum().where(big.rolling(63).sum() > 0)   # earnings-surprise proxy: big move on big volume
    S["above_200dma"] = C / C.rolling(200).mean() - 1
    S["rev5_low_volume"] = (-(C / C.shift(5) - 1)).where(V.rolling(5).mean() < V.rolling(60).mean())
    acc = (C.shift(21) / C.shift(126) - 1) - (C.shift(126) / C.shift(252) - 1)
    S["mom_acceleration"] = acc
    return S


def run(U, W):
    w1, w2 = W.shift(1).fillna(0), W.shift(2).fillna(0)
    return (w2 * U["gap"]).sum(axis=1) + (w1 * U["intra"]).sum(axis=1) - ((w1 - w2).abs() * U["cost"] / 2).sum(axis=1)


def main():
    cells = []
    for U in (universe_large(), universe_smid()):
        idx = U["C"].index; s = pd.Series(idx, index=idx)
        reb = {"M": pd.Series(idx.isin(s.groupby([idx.year, idx.month]).max()), index=idx),
               "W": pd.Series(idx.isin(s.groupby([idx.isocalendar().year.values, idx.isocalendar().week.values]).max()), index=idx)}
        ew = U["trad"].astype(float); ew = ew.div(ew.sum(axis=1).replace(0, np.nan), axis=0)
        bench = run(U, ew.where(reb["M"], np.nan).ffill().fillna(0))
        for name, sc in signals(U).items():
            rk = sc.where(U["trad"]).rank(axis=1, pct=True)
            pick = (rk >= 0.8).astype(float)
            W0 = pick.div(pick.sum(axis=1).replace(0, np.nan), axis=0)
            for rb in ("M", "W"):
                a = run(U, W0.where(reb[rb], np.nan).ffill().fillna(0)) - bench
                ai, ao = a[IS0:IS1], a[OOS0:]
                t = lambda x: float(x.mean() / x.std() * np.sqrt(len(x)))
                cells.append({"universe": U["name"], "signal": name, "rebalance": rb, "is_t": t(ai), "is_excess_pa": float(ai.mean() * 252),
                              "oos_t": t(ao), "oos_excess_pa": float(ao.mean() * 252), "p": float(1 - stats.norm.cdf(t(ai)))})
    cells.sort(key=lambda c: c["p"])
    n = len(cells)
    k = max([i + 1 for i, c in enumerate(cells) if c["p"] <= 0.10 * (i + 1) / n] or [0])
    for i, c in enumerate(cells):
        c["fdr_pass"] = i < k
        c["confirmed"] = bool(c["fdr_pass"] and c["oos_t"] > 1.5 and c["oos_excess_pa"] > 0.02)
    json.dump({"cells": n, "fdr_pass": k, "rows": cells}, open("results/scan_stocks.json", "w"), indent=1)
    print("cells", n, "pass FDR on IS", k, "confirmed OOS", sum(c["confirmed"] for c in cells))
    for c in cells[:14]:
        print(f"{c['universe']:5} {c['signal']:18} {c['rebalance']} IS t {c['is_t']:5.2f} excess {c['is_excess_pa']*100:5.1f}%/yr | OOS t {c['oos_t']:5.2f} excess {c['oos_excess_pa']*100:5.1f}%/yr {'FDR' if c['fdr_pass'] else ''} {'CONFIRMED' if c['confirmed'] else ''}")


main()
