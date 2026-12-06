"""Intraday option-selling families on NIFTY / BANKNIFTY nearest-expiry options (1-minute bars).

Fills: sell at the OPEN of the entry minute, stop-loss per leg on the leg's 1-min HIGH, bought back at
max(stop, bar open) (gap-through filled worse); remaining legs bought back at 15:14 close.
Costs: STT, exchange, GST, stamp, ₹20/order, slippage max(0.5 pt, 0.5%) per side (ql.option_cost_per_leg).
Return basis: P&L / capital, capital = 12% of notional for naked shorts (SPAN+exposure, conservative),
wing width + 3% for defined-risk iron flies.
"""
from __future__ import annotations

import itertools
import pickle
import sys

import numpy as np
import pandas as pd

import ql

SP = ql.Split(is_end="2024-06-30", oos_start="2024-07-01")
EXIT = 359
LOT = {"nifty": 75, "banknifty": 30}
STEP = {"nifty": 50, "banknifty": 100}
DATA = {}


def data(sym):
    if sym not in DATA:
        with open(f"data/opt_{sym}.pkl", "rb") as f:
            DATA[sym] = pickle.load(f)
    return DATA[sym]


def leg_short(a, T, sl, d, lot, be_from=None):
    """Short one option at open[T]; stop at entry*(1+sl). Returns (pnl_points_net, exit_minute, entry)."""
    o, h, c = a[0], a[1], a[3]
    e = float(o[T])
    if not np.isfinite(e) or e <= 0.5:
        return None
    stop = e * (1 + sl) if sl else np.inf
    for m in range(T, EXIT + 1):
        if be_from is not None and m >= be_from:
            stop = min(stop, e)
        if h[m] >= stop:
            x = max(stop, float(o[m]))
            return e - x - ql.option_cost_per_leg(e, x, d, lot), m, e
    x = float(c[EXIT])
    return e - x - ql.option_cost_per_leg(e, x, d, lot), EXIT, e


def leg_long(a, T, d, lot):
    o, c = a[0], a[3]
    e = float(o[T]); x = float(c[EXIT])
    if not np.isfinite(e):
        return None
    return x - e - ql.option_cost_per_leg(e, x, d, lot)


def keep(rec, days_mode):
    if days_mode == "all":
        return True
    if days_mode == "expiry":
        return rec["dte"] == 0
    if days_mode == "non_expiry":
        return rec["dte"] > 0
    if days_mode == "dte1-2":
        return 1 <= rec["dte"] <= 2


def strike_for(rec, T, k, typ, step):
    s = rec["spot"][T]
    return int(round(s * (1 + (k if typ == "CE" else -k)) / step) * step) if k else rec["atm"][T]


def run_short(sym, T, sl, days_mode, mode, k=0.0, wing=None, mask=None):
    D = data(sym)
    lot, step = LOT[sym], STEP[sym]
    days = sorted(D)
    pnl = np.zeros(len(days))
    trades = 0
    for i, d in enumerate(days):
        rec = D[d]
        if not keep(rec, days_mode) or T not in rec["spot"]:
            continue
        if mask is not None and d not in mask:
            continue
        ce = rec["legs"].get((strike_for(rec, T, k, "CE", step), "CE"))
        pe = rec["legs"].get((strike_for(rec, T, k, "PE", step), "PE"))
        if ce is None or pe is None:
            continue
        r1 = leg_short(ce, T, sl, d, lot)
        r2 = leg_short(pe, T, sl, d, lot)
        if r1 is None or r2 is None:
            continue
        if mode == "breakeven" and sl:
            # once one leg is stopped, the other leg's stop moves to its entry price
            first = min(r1[1], r2[1])
            if r1[1] < EXIT and r1[1] <= r2[1]:
                r2 = leg_short(pe, T, sl, d, lot, be_from=first + 1)
            elif r2[1] < EXIT and r2[1] < r1[1]:
                r1 = leg_short(ce, T, sl, d, lot, be_from=first + 1)
        pts = r1[0] + r2[0]
        spot = rec["spot"][T]
        cap = 0.12 * spot
        if wing:
            wc = rec["legs"].get((int(round(spot * (1 + wing) / step) * step), "CE"))
            wp = rec["legs"].get((int(round(spot * (1 - wing) / step) * step), "PE"))
            if wc is None or wp is None:
                continue
            l1, l2 = leg_long(wc, T, d, lot), leg_long(wp, T, d, lot)
            if l1 is None or l2 is None:
                continue
            pts += l1 + l2
            cap = spot * wing + 0.03 * spot
        pnl[i] = pts / cap
        trades += 1
    return pd.Series(pnl, index=pd.to_datetime(days)), trades


def _fam(name, axes, fn):
    runs, trades = {}, {}
    for p in itertools.product(*axes):
        r, t = fn(*p)
        runs[p] = r
        trades[p] = int(t * (r.index >= SP.oos_start).mean())
    return ql.evaluate_family(name, runs, SP, neighbours=ql.neighbours_grid(axes), oos_trades=trades)


def fam_straddle(sym="nifty"):
    axes = [[5, 15, 45], [0.25, 0.4, 0.6, None], ["all", "expiry", "non_expiry"], ["independent", "breakeven"]]
    return _fam(f"short_straddle_{sym}", axes, lambda T, sl, dm, mode: run_short(sym, T, sl, dm, mode))


def fam_strangle(sym="nifty"):
    axes = [[5, 15, 45], [0.01, 0.02], [0.25, 0.4, 0.6, None], ["all", "expiry", "non_expiry"]]
    return _fam(f"short_strangle_{sym}", axes, lambda T, k, sl, dm: run_short(sym, T, sl, dm, "independent", k=k))


def fam_ironfly(sym="nifty"):
    axes = [[5, 15, 45], [0.02, 0.03], [0.4, 0.6, None], ["all", "expiry", "non_expiry"]]
    return _fam(f"iron_fly_{sym}", axes, lambda T, w, sl, dm: run_short(sym, T, sl, dm, "independent", wing=w))


if __name__ == "__main__":
    sym = sys.argv[1] if len(sys.argv) > 1 else "nifty"
    for f in (fam_straddle, fam_strangle, fam_ironfly):
        print(ql.show(f(sym)), flush=True)


def run_put_spread(sym, T, sl, days_mode, sell_k, buy_k, mask=None):
    """Bull put spread: sell the put at sell_k OTM, buy the put at buy_k OTM. Capital = spread width."""
    D = data(sym)
    lot, step = LOT[sym], STEP[sym]
    days = sorted(D)
    pnl = np.zeros(len(days))
    trades = 0
    for i, d in enumerate(days):
        rec = D[d]
        if not keep(rec, days_mode) or T not in rec["spot"] or (mask is not None and d not in mask):
            continue
        sp = rec["spot"][T]
        ks = int(round(sp * (1 - sell_k) / step) * step)
        kb = int(round(sp * (1 - buy_k) / step) * step)
        a_s, a_b = rec["legs"].get((ks, "PE")), rec["legs"].get((kb, "PE"))
        if a_s is None or a_b is None or ks <= kb:
            continue
        r1 = leg_short(a_s, T, sl, d, lot)
        l1 = leg_long(a_b, T, d, lot)
        if r1 is None or l1 is None:
            continue
        pnl[i] = (r1[0] + l1) / (5 * (ks - kb))  # capital = 5x max loss: at most 20% of capital at risk per trade
        trades += 1
    return pd.Series(pnl, index=pd.to_datetime(days)), trades
