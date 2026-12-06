"""Delivery-percentage families (NSE bhavcopy DELIV_PER). Data for day t is public after the close of t; positions rebalance at month-end and trade at the next open (same timing as the other stock families)."""
import glob, itertools, sys
import numpy as np, pandas as pd
import fam_daily as FD, ql

def load():
    dp, dq, tq = {}, {}, {}
    for f in sorted(glob.glob("data/deliv/*.parquet")):
        d = pd.Timestamp(f[-18:-8]); x = pd.read_parquet(f).set_index("SYMBOL")
        dp[d], dq[d], tq[d] = x.DELIV_PER, x.DELIV_QTY, x.TTL_TRD_QNTY
    f = lambda m: pd.DataFrame(m).T.reindex(FD.Cs.index)[FD.STK]
    return f(dp), f(dq), f(tq)

DP, DQ, TQ = load()

def rk(x): return x.where(FD.alive).rank(axis=1, pct=True)

def fam_deliv():
    ret = lambda L: (FD.Cs.shift(21) / FD.Cs.shift(L) - 1)
    mom = (rk(ret(126)) + rk(ret(252))) / 2
    runs = {}
    axes = [["level", "surge", "buy_pressure", "conf_mom"], [20, 60], [10, 20], ["none", "trend"]]
    for kind, w, n, flt in itertools.product(*axes):
        m = DP.rolling(w, min_periods=w // 2).mean()
        if kind == "level":
            sc = rk(m)
        elif kind == "surge":   # recent delivery vs its own norm, only on up-moves
            sc = rk(DP.rolling(5, min_periods=3).mean() / m) * (FD.Cs / FD.Cs.shift(5) - 1 > 0)
        elif kind == "buy_pressure":   # delivered shares on up days minus on down days, relative to volume
            sgn = np.sign(FD.Cs.pct_change()).fillna(0)
            sc = rk((sgn * DQ).rolling(w, min_periods=w // 2).sum() / TQ.rolling(w, min_periods=w // 2).sum())
        else:                   # momentum confirmed by delivery
            sc = 0.5 * mom + 0.5 * rk(m)
        W = FD.topn_weights(sc.where(FD.alive), n, FD.MES, FD.nifty_trend if flt == "trend" else None)
        runs[(kind, w, n, flt)] = FD.run_weights(W)
    return ql.evaluate_family("delivery_pct", runs, FD.SP, bench=FD._bench(), min_oos_obs=200,
                              neighbours=ql.neighbours_grid(axes))

if __name__ == "__main__":
    print("deliv days", DP.dropna(how="all").shape, "coverage", float(DP.notna().mean().mean()))
    res = fam_deliv(); print(ql.show(res))
    for a in sorted(res["all"], key=lambda x: -x["is_sharpe"])[:8]:
        print(a["params"], f"IS SR {a['is_sharpe']:.2f} | OOS SR {a['oos_sharpe']:.2f} CAGR {a['oos_cagr']*100:.1f}%")
