"""Custom strategy found by data analysis: the NIFTY / BANKNIFTY overnight (close -> next open) premium.
Discovery was done on in-sample data only; the weekday subsets are chosen by IN-SAMPLE mean gap (top-k days).
Executed as index futures: buy at the close, sell at the next open. 10-year daily index data (2016-2026)."""
import itertools, sys
import numpy as np, pandas as pd
import ql

SP = ql.Split(is_end="2022-12-31", oos_start="2023-01-01")
COST = ql.COSTS["index_futures"] + 0.0001   # round trip incl. 1 bp extra slippage on the open
p = pd.read_parquet("data/daily.parquet")

def idx_df(sym):
    d = p[p.sym == sym].set_index("date").sort_index()
    d["gap"] = d.o / d.c.shift(1) - 1
    d["dow"] = d.index.dayofweek
    d["ma200"] = d.c.rolling(200).mean().shift(0)
    d["ma100"] = d.c.rolling(100).mean().shift(0)
    return d

def fam_overnight():
    runs = {}; trades = {}
    for sym in ("NIFTY-50", "NIFTY-BANK"):
        d = idx_df(sym)
        isd = d[d.index <= SP.is_end]
        dow_mean = isd.groupby("dow").gap.mean().sort_values(ascending=False)
        sets = {"all": [0, 1, 2, 3, 4], "no_mon": [1, 2, 3, 4], "top3_IS": list(dow_mean.index[:3]), "top2_IS": list(dow_mean.index[:2])}
        for (sn, days), flt in itertools.product(sets.items(), ["none", "trend200", "trend100"]):
            # signal known at the previous close: trend on the close of day t-1 decides holding night t-1 -> t
            ok = d.dow.shift(1).isin(days)
            if flt == "trend200": ok &= (d.c.shift(1) > d.ma200.shift(1))
            if flt == "trend100": ok &= (d.c.shift(1) > d.ma100.shift(1))
            r = (d.gap * ok - ok * (COST + ql.futures_stt_extra(d.index))).fillna(0.0)
            runs[(sym, sn, flt)] = r
            trades[(sym, sn, flt)] = int(ok[d.index >= SP.oos_start].sum())
    print("IS day ranking (NIFTY):", dict(zip(idx_df('NIFTY-50').loc[:SP.is_end].groupby('dow').gap.mean().sort_values(ascending=False).index, [1,2,3,4,5])))
    return ql.evaluate_family("overnight_index", runs, SP, neighbours=None, oos_trades=trades, min_oos_obs=100)

if __name__ == "__main__":
    res = fam_overnight(); print(ql.show(res))
    for a in sorted(res["all"], key=lambda x: -x["is_sharpe"])[:8]:
        print(a["params"], f"IS SR {a['is_sharpe']:.2f} CAGR {a['is_cagr']*100:.1f}% | OOS SR {a['oos_sharpe']:.2f} CAGR {a['oos_cagr']*100:.1f}%")
