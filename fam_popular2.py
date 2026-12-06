"""Another batch of widely discussed strategies: calendar effects (day-of-week, sell-in-May/Halloween, Santa), IBS and N-down-days dip buying on the index,
and stock selectors: Minervini trend template, Turtle (Donchian) breakouts."""
import itertools, numpy as np, pandas as pd
import ql, fam_forum as FF, fam_daily as FD
SP = ql.Split(is_end="2022-12-31", oos_start="2023-01-01")

def fam_calendar_dip():
    runs, trades = {}, {}
    for sym in ("NIFTY-50", "NIFTY-BANK"):
        d = FF.idx(sym); c = d.c; i = d.index
        nxt_dow = pd.Series(i.dayofweek, index=i).shift(-1)
        sigs = {}
        for k in range(5): sigs[("dow", k, 0)] = (nxt_dow == k).astype(float)
        m = pd.Series(i.month, index=i)
        sigs[("sell_in_may", 0, 0)] = m.isin([11, 12, 1, 2, 3, 4]).astype(float)
        sigs[("halloween_inverse", 0, 0)] = m.isin([5, 6, 7, 8, 9, 10]).astype(float)
        last5 = (m == 12) & (pd.Series(i.day, index=i) >= 24); first2 = (m == 1) & (pd.Series(i.day, index=i) <= 4)
        sigs[("santa", 0, 0)] = (last5 | first2).astype(float)
        ibs = (c - d.l) / (d.h - d.l); ma200 = c.rolling(200).mean()
        for th, flt in itertools.product([0.1, 0.2, 0.3], ["none", "trend200"]):
            s = (ibs < th).astype(float)
            if flt == "trend200": s = s * (c > ma200)
            sigs[("ibs", th, flt)] = s
        down = (c.diff() < 0)
        for n, hold in itertools.product([2, 3, 4], [1, 3]):
            trig = down.rolling(n).sum() == n
            sigs[("down_days", n, hold)] = trig.astype(float).rolling(hold, min_periods=1).max()
        for k, sg in sigs.items():
            r, t = FF.run_pos(d, sg.fillna(0))
            runs[(sym, k)] = r; trades[(sym, k)] = int(t * (r.index >= SP.oos_start).mean())
    return ql.evaluate_family("popular_calendar_ibs_dip", runs, SP, oos_trades=trades, min_oos_obs=200)

def fam_minervini_turtle():
    C, alive = FD.Cs, FD.alive
    ma50, ma150, ma200 = (C.rolling(n).mean() for n in (50, 150, 200))
    hi52, lo52 = C.rolling(252).max(), C.rolling(252).min()
    tt = (C > ma150) & (ma150 > ma200) & (ma200 > ma200.shift(21)) & (C > ma50) & (C > 1.3 * lo52) & (C > 0.75 * hi52)
    runs = {}
    for rsw, n, flt in itertools.product([126, 252], [10, 20], ["none", "trend"]):
        rs = (C.shift(21) / C.shift(rsw) - 1)
        sc = rs.where(alive & tt)
        W = FD.topn_weights(sc, n, FD.MES, FD.nifty_trend if flt == "trend" else None)
        runs[("minervini", rsw, n, flt)] = FD.run_weights(W)
    for dn, n, flt in itertools.product([20, 55, 100], [10, 20], ["none", "trend"]):
        brk = C >= C.rolling(dn).max()
        mom = (C.shift(21) / C.shift(126) - 1)
        sc = mom.where(alive & brk)
        W = FD.topn_weights(sc, n, FD.MES, FD.nifty_trend if flt == "trend" else None)
        runs[("turtle", dn, n, flt)] = FD.run_weights(W)
    return ql.evaluate_family("popular_minervini_turtle", runs, FD.SP, bench=FD._bench(), min_oos_obs=200)

if __name__ == "__main__":
    for f in (fam_calendar_dip, fam_minervini_turtle):
        res = f(); print(ql.show(res))
        for a in sorted(res["all"], key=lambda x: -x["is_sharpe"])[:5]:
            print("  ", a["params"], f"IS SR {a['is_sharpe']:.2f} | OOS SR {a['oos_sharpe']:.2f} CAGR {a['oos_cagr']*100:.1f}%")
