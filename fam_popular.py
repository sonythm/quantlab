"""More 'popular thread' strategies: daily RSI14 / Bollinger reversion / NR7 & inside-bar breakout, Camarilla pivots (intraday), 15-min Supertrend (intraday)."""
import itertools, numpy as np, pandas as pd
import ql, fam_forum as FF, fam_intraday as FI
SP = ql.Split(is_end="2022-12-31", oos_start="2023-01-01")
SP_I = FI.SP
CI = FI.COST

def rsi(c, n):
    d = c.diff(); up = d.clip(lower=0).ewm(alpha=1/n, adjust=False).mean(); dn = (-d.clip(upper=0)).ewm(alpha=1/n, adjust=False).mean()
    return 100 - 100 / (1 + up / dn)

def fam_daily_popular():
    runs, trades = {}, {}
    for sym in ("NIFTY-50", "NIFTY-BANK"):
        d = FF.idx(sym); c = d.c
        sigs = {}
        for n, lo, hi in itertools.product([7, 14], [25, 30, 35], [65, 70, 75]):   # RSI mean reversion: long below lo until above 50
            r = rsi(c, n); pos = pd.Series(0.0, index=d.index); cur = 0
            for i, v in enumerate(r.values):
                if cur == 0 and v < lo: cur = 1
                elif cur == 1 and v > 50: cur = 0
                pos.iloc[i] = cur
            sigs[("rsi_rev", n, lo, hi)] = pos
        for n, k in itertools.product([20, 50], [1.5, 2.0, 2.5]):                    # Bollinger: long below lower band until mean
            m, s = c.rolling(n).mean(), c.rolling(n).std(); pos = pd.Series(0.0, index=d.index); cur = 0
            for i, (v, mm, ss) in enumerate(zip(c.values, m.values, s.values)):
                if np.isnan(ss): continue
                if cur == 0 and v < mm - k * ss: cur = 1
                elif cur == 1 and v > mm: cur = 0
                pos.iloc[i] = cur
            sigs[("boll_rev", n, k, 0)] = pos
        rng = d.h - d.l                                                            # NR7 / inside-bar breakout next day, 1-day hold
        nr7 = rng == rng.rolling(7).min(); inside = (d.h < d.h.shift(1)) & (d.l > d.l.shift(1))
        for name, cond in (("nr7", nr7), ("inside", inside)):
            sigs[(name, 0, 0, 0)] = cond.astype(float)
        for k, sg in sigs.items():
            if k[0] in ("nr7", "inside"):   # direction = prior-day close vs open; hold one day
                r_ = np.where(sg.shift(1).fillna(0) > 0, np.sign(d.c.shift(1) - d.o.shift(1)) * (d.c / d.o - 1) - (2 * FF.SIDE + ql.futures_stt_extra(d.index)), 0.0)
                r = pd.Series(r_, index=d.index).fillna(0.0); t = int((sg > 0).sum())
            else:
                r, t = FF.run_pos(d, sg)
            runs[(sym, k)] = r; trades[(sym, k)] = int(t * (r.index >= SP.oos_start).mean())
    return ql.evaluate_family("popular_daily_rsi_boll_nr7", runs, SP, oos_trades=trades, min_oos_obs=200)

def fam_camarilla():
    axes = [["NIFTY", "BANKNIFTY"], ["reversal", "breakout"], [1.0, 1.5, 2.0]]
    runs, trades = {}, {}
    for sym, mode, rr in itertools.product(*axes):
        days, a, pc = FI.DATA[sym]; o, h, l, c = a["open"], a["high"], a["low"], a["close"]
        n = len(days); pnl = np.zeros(n); nt = 0
        dh, dl, dc = h.max(axis=1), l.min(axis=1), c[:, -1]
        for i in range(1, n):
            H, L, C = dh[i-1], dl[i-1], dc[i-1]; R = H - L
            if not np.isfinite(R) or R <= 0: continue
            h3, l3, h4, l4 = C + 1.1 * R / 4, C - 1.1 * R / 4, C + 1.1 * R / 2, C - 1.1 * R / 2
            pos, entry, tgt, sl = 0, 0.0, 0.0, 0.0
            for m in range(1, FI.EXIT_MIN):
                if pos == 0:
                    if mode == "reversal":
                        if h[i, m-1] >= h3 and c[i, m] < h3 and m + 1 < FI.EXIT_MIN: pos, entry, tgt, sl = -1, o[i, m+1], C, h4
                        elif l[i, m-1] <= l3 and c[i, m] > l3 and m + 1 < FI.EXIT_MIN: pos, entry, tgt, sl = 1, o[i, m+1], C, l4
                    else:
                        if c[i, m] > h4 and m + 1 < FI.EXIT_MIN: pos, entry, tgt, sl = 1, o[i, m+1], h4 + rr * (h4 - h3), h3
                        elif c[i, m] < l4 and m + 1 < FI.EXIT_MIN: pos, entry, tgt, sl = -1, o[i, m+1], l4 - rr * (l3 - l4), l3
                    if pos != 0: nt += 1; start = m + 1
                    continue
                if m < start: continue
                if pos == 1 and l[i, m] <= sl: pnl[i] = min(sl, o[i, m]) / entry - 1 - FI.COST_D[sym][i]; pos = 9; break
                if pos == -1 and h[i, m] >= sl: pnl[i] = entry / max(sl, o[i, m]) - 1 - FI.COST_D[sym][i]; pos = 9; break
                if pos == 1 and h[i, m] >= tgt: pnl[i] = tgt / entry - 1 - FI.COST_D[sym][i]; pos = 9; break
                if pos == -1 and l[i, m] <= tgt: pnl[i] = entry / tgt - 1 - FI.COST_D[sym][i]; pos = 9; break
            if pos in (1, -1):
                x = c[i, FI.EXIT_MIN - 1]; pnl[i] = (x / entry - 1 if pos == 1 else entry / x - 1) - FI.COST_D[sym][i]
        r = FI.series(days, pnl); runs[(sym, mode, rr)] = r; trades[(sym, mode, rr)] = int(nt * (r.index >= SP_I.oos_start).mean())
    return ql.evaluate_family("camarilla_pivots", runs, SP_I, oos_trades=trades)

def fam_supertrend15():
    runs, trades = {}, {}
    for sym, n, m in itertools.product(["NIFTY", "BANKNIFTY"], [7, 10, 14], [2, 3]):
        days, a, pc = FI.DATA[sym]; nd = len(days); B = 25
        def agg(x, f): return f(x[:, :375].reshape(nd, B, 15), axis=2)
        o15, c15 = a["open"][:, :375].reshape(nd, B, 15)[:, :, 0], a["close"][:, :375].reshape(nd, B, 15)[:, :, -1]
        h15, l15 = agg(a["high"], np.max), agg(a["low"], np.min)
        d15 = pd.DataFrame({"h": h15.ravel(), "l": l15.ravel(), "c": c15.ravel()})
        st = FF.supertrend(d15.assign(), n, m).values.reshape(nd, B)
        o2, c2 = o15, c15; pnl = np.zeros(nd)
        for i in range(nd):
            dirn = st[i]; tot = 0.0; trades_i = 0
            pos = dirn[0]; e = o2[i, 1]    # enter at 2nd bar open following the first bar's signal
            for b in range(1, B - 1):
                if dirn[b] != pos:        # flip at close of bar b -> switch at open of b+1
                    x = o2[i, b + 1]; tot += pos * (x / e - 1) - FI.COST_D[sym][i]; pos = dirn[b]; e = x; trades_i += 1
            x = c2[i, B - 1]; tot += pos * (x / e - 1) - FI.COST_D[sym][i]
            pnl[i] = tot
        r = FI.series(days, pnl); runs[(sym, n, m)] = r; trades[(sym, n, m)] = int(nd * (r.index >= SP_I.oos_start).mean())
    return ql.evaluate_family("supertrend_15min_intraday", runs, SP_I, oos_trades=trades)

if __name__ == "__main__":
    for f in (fam_daily_popular, fam_camarilla, fam_supertrend15):
        res = f(); print(ql.show(res))
        for a in sorted(res["all"], key=lambda x: -x["is_sharpe"])[:4]:
            print("  ", a["params"], f"IS SR {a['is_sharpe']:.2f} | OOS SR {a['oos_sharpe']:.2f} CAGR {a['oos_cagr']*100:.1f}%")
