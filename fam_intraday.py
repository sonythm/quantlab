"""Intraday index families on 1-minute NIFTY / BANKNIFTY (2021-05 .. 2026-07). Traded as index futures
(index price used as the futures price; basis ignored), 1x notional (returns are NOT on margin: a 15% margin basis would multiply returns and drawdowns ~6x), flat by 15:20, cost per round trip.
Fills: signals use completed 1-min bars; entry at the NEXT bar's open; stops filled at the stop price
or worse (bar open if it gaps through).
"""
from __future__ import annotations

import itertools
import sys

import numpy as np
import pandas as pd

import ql
import paths

SP = ql.Split(is_end="2024-06-30", oos_start="2024-07-01")
COST = ql.COSTS["index_futures"]
SRC = paths.TRADE + "/1min_clean/index/{}.parquet"
NMIN = 375  # 09:15 .. 15:29


def load(sym: str):
    df = pd.read_parquet(SRC.format(sym), columns=["timestamp", "open", "high", "low", "close"])
    ts = df["timestamp"]
    mins = (ts.dt.hour * 60 + ts.dt.minute) - (9 * 60 + 15)
    df = df[(mins >= 0) & (mins < NMIN)].copy()
    df["m"] = mins[(mins >= 0) & (mins < NMIN)].values
    df["d"] = ts.dt.strftime("%Y-%m-%d")[df.index]
    days = sorted(df["d"].unique())
    di = {d: i for i, d in enumerate(days)}
    shape = (len(days), NMIN)
    arr = {}
    for c in ("open", "high", "low", "close"):
        a = np.full(shape, np.nan, dtype=np.float64)
        a[df["d"].map(di).values, df["m"].values] = df[c].values
        arr[c] = a
    # forward fill missing minutes within the day (close), open/high/low default to close
    cl = pd.DataFrame(arr["close"]).ffill(axis=1).values
    for c in ("open", "high", "low"):
        arr[c] = np.where(np.isnan(arr[c]), cl, arr[c])
    arr["close"] = cl
    good = np.isfinite(cl).sum(axis=1) >= 300
    days = [d for d, g in zip(days, good) if g]
    for c in arr:
        arr[c] = arr[c][good]
    prev_close = np.concatenate([[np.nan], arr["close"][:-1, -1]])
    return pd.Index(days), arr, prev_close


DATA = {s: load(s) for s in ("NIFTY", "BANKNIFTY")}
EXIT_MIN = 15 * 60 + 20 - (9 * 60 + 15)  # 15:20 -> 365
COST_D = {s: COST + ql.futures_stt_extra(d) for s, (d, _, _) in DATA.items()}   # per-day cost incl. 2026 futures STT


def series(days, pnl):
    return pd.Series(pnl, index=pd.to_datetime(days))


def orb(sym, M, stop, direction):
    days, a, pc = DATA[sym]
    cst = COST_D[sym]
    o, h, l, c = a["open"], a["high"], a["low"], a["close"]
    n = len(days)
    pnl = np.zeros(n)
    trades = 0
    for i in range(n):
        hi, lo = h[i, :M].max(), l[i, :M].min()
        if not np.isfinite(hi) or hi <= lo:
            continue
        gapd = np.sign(o[i, 0] - pc[i]) if np.isfinite(pc[i]) else 0
        pos, entry, sl = 0, 0.0, 0.0
        for m in range(M, EXIT_MIN):
            if pos == 0:
                if c[i, m] > hi and direction in ("both", "long", "gap") and (direction != "gap" or gapd > 0):
                    if m + 1 >= EXIT_MIN:
                        break
                    pos, entry = 1, o[i, m + 1]
                    sl = lo if stop == "opp" else (hi + lo) / 2
                    trades += 1
                    start = m + 1
                elif c[i, m] < lo and direction in ("both", "short", "gap") and (direction != "gap" or gapd < 0):
                    if m + 1 >= EXIT_MIN:
                        break
                    pos, entry = -1, o[i, m + 1]
                    sl = hi if stop == "opp" else (hi + lo) / 2
                    trades += 1
                    start = m + 1
                continue
            # in position: check stop on this bar (from the entry bar onward)
            if pos == 1 and l[i, m] <= sl:
                px = min(sl, o[i, m])
                pnl[i] = px / entry - 1 - cst[i]
                pos = 9
                break
            if pos == -1 and h[i, m] >= sl:
                px = max(sl, o[i, m])
                pnl[i] = entry / px - 1 - cst[i]
                pos = 9
                break
        if pos in (1, -1):
            px = c[i, EXIT_MIN - 1]
            pnl[i] = (px / entry - 1 if pos == 1 else entry / px - 1) - cst[i]
    return series(days, pnl), trades


def fam_orb():
    axes = [["NIFTY", "BANKNIFTY"], [5, 15, 30, 60], ["opp", "mid"], ["both", "long", "gap"]]
    runs, trades = {}, {}
    for p in itertools.product(*axes):
        r, t = orb(*p)
        runs[p] = r
        trades[p] = int(t * (r.index >= SP.oos_start).mean())
    return ql.evaluate_family("orb_index_futures", runs, SP, neighbours=ql.neighbours_grid(axes), oos_trades=trades)


def fam_gap():
    axes = [["NIFTY", "BANKNIFTY"], [0.3, 0.5, 0.8], ["fade", "follow"], [60, 120, 360]]
    runs, trades = {}, {}
    for sym, g, mode, hold in itertools.product(*axes):
        days, a, pc = DATA[sym]
        cst = COST_D[sym]
        o, c = a["open"], a["close"]
        gap = (o[:, 0] / pc - 1) * 100
        sig = np.where(np.abs(gap) >= g, np.sign(gap), 0) * (-1 if mode == "fade" else 1)
        entry = o[:, 1]
        ex = c[:, min(1 + hold, EXIT_MIN) - 1]
        pnl = np.where(sig != 0, sig * (ex / entry - 1) - cst, 0.0)
        pnl = np.nan_to_num(pnl)
        r = series(days, pnl)
        runs[(sym, g, mode, hold)] = r
        trades[(sym, g, mode, hold)] = int(((sig != 0) & (r.index >= SP.oos_start)).sum())
    return ql.evaluate_family("gap_fade_follow", runs, SP, neighbours=ql.neighbours_grid(axes), oos_trades=trades)


def fam_intraday_momentum():
    """First-window return (prev close -> end of first window) predicts the last window (Gao et al. 2018)."""
    axes = [["NIFTY", "BANKNIFTY"], [30, 60], [30, 60], [0.0, 0.25]]
    runs, trades = {}, {}
    for sym, fw, lw, th in itertools.product(*axes):
        days, a, pc = DATA[sym]
        cst = COST_D[sym]
        o, c = a["open"], a["close"]
        r1 = (c[:, fw - 1] / pc - 1) * 100
        sig = np.where(np.abs(r1) > th, np.sign(r1), 0)
        ent_m = EXIT_MIN - lw
        pnl = np.nan_to_num(np.where(sig != 0, sig * (c[:, EXIT_MIN - 1] / o[:, ent_m] - 1) - cst, 0.0))
        r = series(days, pnl)
        runs[(sym, fw, lw, th)] = r
        trades[(sym, fw, lw, th)] = int(((sig != 0) & (r.index >= SP.oos_start)).sum())
    return ql.evaluate_family("intraday_momentum", runs, SP, neighbours=ql.neighbours_grid(axes), oos_trades=trades)


def fam_ma_reversion():
    """Fade stretched 1-min moves: z = (close - MA_n)/std_n; enter on |z|>k against the move; exit at MA or after H minutes."""
    axes = [["NIFTY", "BANKNIFTY"], [30, 60], [2.0, 2.5, 3.0], [15, 30]]
    runs, trades = {}, {}
    for sym, n, k, H in itertools.product(*axes):
        days, a, pc = DATA[sym]
        cst = COST_D[sym]
        o, c = a["open"], a["close"]
        cs = pd.DataFrame(c)
        ma = cs.T.rolling(n).mean().T.values
        sd = cs.T.rolling(n).std().T.values
        z = (c - ma) / sd
        pnl = np.zeros(len(days))
        nt = 0
        oos0 = np.searchsorted(np.array(days), SP.oos_start)
        oos_t = 0
        for i in range(len(days)):
            m = n + 15
            tot = 0.0
            while m < EXIT_MIN - 2:
                if np.isfinite(z[i, m]) and abs(z[i, m]) > k:
                    side = -np.sign(z[i, m])
                    e = o[i, m + 1]
                    j = m + 1
                    while j < min(m + 1 + H, EXIT_MIN - 1):
                        if (side > 0 and c[i, j] >= ma[i, j]) or (side < 0 and c[i, j] <= ma[i, j]):
                            break
                        j += 1
                    x = c[i, j]
                    tot += side * (x / e - 1) - cst[i]
                    nt += 1
                    if i >= oos0:
                        oos_t += 1
                    m = j + 1
                else:
                    m += 1
            pnl[i] = tot
        r = series(days, pnl)
        runs[(sym, n, k, H)] = r
        trades[(sym, n, k, H)] = oos_t
    return ql.evaluate_family("intraday_mean_reversion", runs, SP, neighbours=ql.neighbours_grid(axes), oos_trades=trades)


def fam_trend_day():
    """If by time T the price is beyond the opening range by x%, ride it to 15:20 with the OR as stop."""
    axes = [["NIFTY", "BANKNIFTY"], [90, 150, 210], [0.2, 0.4]]
    runs, trades = {}, {}
    for sym, T, x in itertools.product(*axes):
        days, a, pc = DATA[sym]
        cst = COST_D[sym]
        o, h, l, c = a["open"], a["high"], a["low"], a["close"]
        hi, lo = h[:, :30].max(axis=1), l[:, :30].min(axis=1)
        p = c[:, T - 1]
        sig = np.where(p > hi * (1 + x / 100), 1, np.where(p < lo * (1 - x / 100), -1, 0))
        pnl = np.zeros(len(days))
        for i in np.where(sig != 0)[0]:
            e = o[i, T]
            sl = lo[i] if sig[i] > 0 else hi[i]
            out = c[i, EXIT_MIN - 1]
            for m in range(T, EXIT_MIN):
                if sig[i] > 0 and l[i, m] <= sl:
                    out = min(sl, o[i, m]); break
                if sig[i] < 0 and h[i, m] >= sl:
                    out = max(sl, o[i, m]); break
            pnl[i] = sig[i] * (out / e - 1) - cst[i]
        r = series(days, pnl)
        runs[(sym, T, x)] = r
        trades[(sym, T, x)] = int(((sig != 0) & (r.index >= SP.oos_start)).sum())
    return ql.evaluate_family("trend_day_continuation", runs, SP, neighbours=ql.neighbours_grid(axes), oos_trades=trades)


if __name__ == "__main__":
    fams = [fam_orb, fam_gap, fam_intraday_momentum, fam_trend_day, fam_ma_reversion]
    only = sys.argv[1:] or [f.__name__ for f in fams]
    for f in fams:
        if f.__name__ in only:
            print(ql.show(f()), flush=True)
