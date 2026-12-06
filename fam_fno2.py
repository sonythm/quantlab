"""Round 3 option families: practitioner rule styles not yet tested.
(A) straddle with a COMBINED-premium stop (MTM style) incl. late entries (12:00, 13:30),
(B) straddle with per-leg stop and ONE re-entry when the leg comes back to its entry price,
(C) expiry-day afternoon OTM strangle (gamma decay play).
Same conventions as fam_options: sell at the OPEN of the entry minute, nearest-expiry options, costs per leg
(ql.option_cost_per_leg), capital = 12% of notional for naked shorts, exit at 15:14 close.
Spot at arbitrary minutes comes from the 1-min index file; strikes are the nearest ones present in the data.
Combined stop is checked on minute CLOSES and filled at the NEXT minute's open (no look-ahead)."""
from __future__ import annotations

import itertools
import sys

import numpy as np
import pandas as pd

import fam_options as FO
import ql

SP = FO.SP
EXIT = FO.EXIT
REGIME = "2024-11-20"          # SEBI: one weekly expiry per exchange from this date
_IDX = {}


def spot_at(sym, d, T):
    if sym not in _IDX:
        import fam_intraday as FI
        days, a, _ = FI.DATA["NIFTY" if sym == "nifty" else "BANKNIFTY"]
        _IDX[sym] = ({x: i for i, x in enumerate(days)}, a["open"])
    di, o = _IDX[sym]
    i = di.get(d)
    return None if i is None else float(o[i, T])


def pick(rec, target, typ, tol=0.004):
    best, bd = None, 9.0
    for (k, t), a in rec["legs"].items():
        if t != typ:
            continue
        dd = abs(k / target - 1)
        if dd < bd:
            best, bd = (k, a), dd
    return best if best and bd <= tol else None


def _days(sym, days_mode):
    D = FO.data(sym)
    return D, [d for d in sorted(D) if FO.keep(D[d], days_mode)]


def _series(D, out):
    s = pd.Series(0.0, index=pd.to_datetime(sorted(D)))
    for d, v in out.items():
        s[pd.Timestamp(d)] = v
    return s


# ---------------------------------------------------------------- (A) combined-premium stop
def run_combined(sym, T, sl, days_mode):
    D, days = _days(sym, days_mode)
    lot = FO.LOT[sym]
    out, n = {}, 0
    for d in days:
        rec = D[d]
        s = spot_at(sym, d, T)
        if not s:
            continue
        ce, pe = pick(rec, s, "CE"), pick(rec, s, "PE")
        if not ce or not pe or ce[0] != pe[0]:
            continue
        a, b = ce[1], pe[1]
        e1, e2 = float(a[0, T]), float(b[0, T])
        if not (np.isfinite(e1) and np.isfinite(e2)) or min(e1, e2) <= 0.5:
            continue
        stop = (e1 + e2) * (1 + sl)
        x1, x2 = float(a[3, EXIT]), float(b[3, EXIT])
        for m in range(T, EXIT):
            if a[3, m] + b[3, m] >= stop:
                x1, x2 = float(a[0, m + 1]), float(b[0, m + 1])
                break
        pts = (e1 - x1) + (e2 - x2) - ql.option_cost_per_leg(e1, x1, d, lot) - ql.option_cost_per_leg(e2, x2, d, lot)
        out[d] = pts / (0.12 * s)
        n += 1
    return _series(D, out), n


# ---------------------------------------------------------------- (B) per-leg stop with one re-entry
def leg_reentry(a, T, sl, d, lot):
    o, h, c = a[0], a[1], a[3]
    e = float(o[T])
    if not np.isfinite(e) or e <= 0.5:
        return None
    total, m, entries = 0.0, T, 0
    while entries < 2:
        entries += 1
        stop = e * (1 + sl)
        hit = None
        for j in range(m, EXIT + 1):
            if h[j] >= stop:
                hit = j
                break
        if hit is None:
            x = float(c[EXIT])
            return total + e - x - ql.option_cost_per_leg(e, x, d, lot)
        x = max(stop, float(o[hit]))
        total += e - x - ql.option_cost_per_leg(e, x, d, lot)
        if entries == 2:
            return total
        # re-enter once when the leg closes back at/below the ORIGINAL entry; sell at next minute's open
        orig = float(o[T])
        nxt = None
        for j in range(hit + 1, EXIT - 1):
            if c[j] <= orig:
                nxt = j + 1
                break
        if nxt is None:
            return total
        e, m = float(o[nxt]), nxt
    return total


def run_reentry(sym, T, sl, days_mode):
    D, days = _days(sym, days_mode)
    lot, step = FO.LOT[sym], FO.STEP[sym]
    out, n = {}, 0
    for d in days:
        rec = D[d]
        if T not in rec["spot"]:
            continue
        ce = rec["legs"].get((FO.strike_for(rec, T, 0, "CE", step), "CE"))
        pe = rec["legs"].get((FO.strike_for(rec, T, 0, "PE", step), "PE"))
        if ce is None or pe is None:
            continue
        r1, r2 = leg_reentry(ce, T, sl, d, lot), leg_reentry(pe, T, sl, d, lot)
        if r1 is None or r2 is None:
            continue
        out[d] = (r1 + r2) / (0.12 * rec["spot"][T])
        n += 1
    return _series(D, out), n


# ---------------------------------------------------------------- (C) expiry-day afternoon OTM strangle
def run_expiry_pm(sym, T, k, sl):
    D, days = _days(sym, "expiry")
    lot = FO.LOT[sym]
    out, n = {}, 0
    for d in days:
        rec = D[d]
        s = spot_at(sym, d, T)
        if not s:
            continue
        ce, pe = pick(rec, s * (1 + k), "CE", 0.003), pick(rec, s * (1 - k), "PE", 0.003)
        if not ce or not pe:
            continue
        pts = 0.0
        ok = True
        for _, a in (ce, pe):
            r = FO.leg_short(a, T, sl, d, lot)
            if r is None:
                ok = False
                break
            pts += r[0]
        if not ok:
            continue
        out[d] = pts / (0.12 * s)
        n += 1
    return _series(D, out), n


def _fam(name, axes, fn):
    runs, trades = {}, {}
    for p in itertools.product(*axes):
        r, t = fn(*p)
        runs[p] = r
        trades[p] = int(t * (r.index >= SP.oos_start).mean())
    res = ql.evaluate_family(name, runs, SP, neighbours=ql.neighbours_grid(axes), oos_trades=trades)
    best = runs[tuple(res["best_params"])]
    post = best[best.index >= REGIME]
    res["post_regime"] = ql.metrics(post[post != 0]) if (post != 0).sum() > 5 else None
    res["post_regime_daily"] = ql.metrics(post)
    return res


def fam_combined(sym):
    axes = [[5, 45, 165, 255], [0.2, 0.3, 0.5], ["all", "expiry", "non_expiry"]]
    return _fam(f"combined_stop_straddle_{sym}", axes, lambda T, sl, dm: run_combined(sym, T, sl, dm))


def fam_reentry(sym):
    axes = [[5, 15, 45], [0.25, 0.4], ["all", "expiry", "non_expiry"]]
    return _fam(f"reentry_straddle_{sym}", axes, lambda T, sl, dm: run_reentry(sym, T, sl, dm))


def fam_expiry_pm(sym):
    axes = [[225, 255, 285], [0.005, 0.01], [0.5, 1.0, None]]
    return _fam(f"expiry_pm_strangle_{sym}", axes, lambda T, k, sl: run_expiry_pm(sym, T, k, sl))


if __name__ == "__main__":
    sym = sys.argv[1] if len(sys.argv) > 1 else "nifty"
    for f in (fam_combined, fam_reentry, fam_expiry_pm):
        r = f(sym)
        pr = r["post_regime_daily"]
        print(ql.show(r), f"| post-2024-11-20 SR {pr['sharpe']:.2f} CAGR {pr['cagr']*100:.1f}%", flush=True)
