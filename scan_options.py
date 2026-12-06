"""Discovery scan, index options (1-min, nearest expiry): where is the premium actually paid?
(a) sell the ATM straddle for one 45-minute window, by days-to-expiry (0..4) and time of day;
(b) overnight: sell the ATM straddle at 15:15 and buy it back at 09:20 next session (same contract), by weekday;
(c) expiry day only, conditional on the morning: sell at 11:00 if the first 105 minutes were quiet / busy.
Costs per leg included. Return = P&L / (12% of spot). IS <= 2024-06, BH-FDR 10% across all cells, OOS confirmation."""
import json, numpy as np, pandas as pd
from scipy import stats
import fam_options as FO, fam_fno2 as F2, ql

IS1 = "2024-06-30"
cells = []


def straddle(sym, rec, d, T0, T1, rec2=None, d2=None, T2=None):
    s = F2.spot_at(sym, d, T0)
    if not s: return None
    ce, pe = F2.pick(rec, s, "CE"), F2.pick(rec, s, "PE")
    if not ce or not pe or ce[0] != pe[0]: return None
    lot = FO.LOT[sym]; tot = 0.0
    for (k, a), typ in ((ce, "CE"), (pe, "PE")):
        e = float(a[0, T0])
        if rec2 is None:
            x = float(a[3, T1])
        else:
            b = rec2["legs"].get((k, typ))
            if b is None: return None
            x = float(b[0, T2])
        if not (np.isfinite(e) and np.isfinite(x)) or e <= 0.5: return None
        tot += e - x - ql.option_cost_per_leg(e, x, d, lot)
    return tot / (0.12 * s)


def add(sym, kind, detail, obs):
    s = pd.Series(obs)
    if len(s) < 30: return
    s.index = pd.to_datetime(s.index)
    def tt(x): return (float(x.mean() / x.std() * np.sqrt(len(x))) if len(x) > 15 and x.std() > 0 else 0.0, float(x.mean() * 100), int(len(x)), float((x > 0).mean()) if len(x) else 0)
    i, o = tt(s[:IS1]), tt(s[IS1:])
    cells.append({"sym": sym, "kind": kind, "detail": detail, "is_t": i[0], "is_pct": i[1], "is_n": i[2], "oos_t": o[0], "oos_pct": o[1], "oos_n": o[2], "oos_win": o[3]})


for sym in ("nifty", "banknifty"):
    D = FO.data(sym); days = sorted(D)
    for dte in range(5):
        for T0 in range(5, 330, 45):
            obs = {}
            for d in days:
                if D[d]["dte"] == dte:
                    v = straddle(sym, D[d], d, T0, min(T0 + 45, 359))
                    if v is not None: obs[d] = v
            h, m = divmod(555 + T0, 60)
            add(sym, "window45", f"dte{dte} {h:02d}:{m:02d}", obs)
    for w in range(5):
        obs = {}
        for d, d2 in zip(days[:-1], days[1:]):
            if pd.Timestamp(d).dayofweek == w and D[d]["dte"] > 0 and D[d2]["expiry"] == D[d]["expiry"]:
                v = straddle(sym, D[d], d, 360, None, D[d2], d2, 5)
                if v is not None: obs[d] = v
        add(sym, "overnight", "Mon Tue Wed Thu Fri".split()[w] + " close -> next 09:20", obs)
    quiet, busy, rng = {}, {}, {}
    for d in days:
        if D[d]["dte"] == 0:
            s0, s1 = F2.spot_at(sym, d, 0), F2.spot_at(sym, d, 105)
            if s0 and s1: rng[d] = abs(s1 / s0 - 1)
    med = np.median([v for d, v in rng.items() if d <= IS1])
    for d, r in rng.items():
        v = straddle(sym, D[d], d, 105, 359)
        if v is not None: (quiet if r < med else busy)[d] = v
    add(sym, "expiry_11:00", "after a quiet morning", quiet); add(sym, "expiry_11:00", "after a busy morning", busy)

for c in cells: c["p"] = float(1 - stats.norm.cdf(c["is_t"]))
cells.sort(key=lambda x: x["p"]); n = len(cells)
k = max([i + 1 for i, x in enumerate(cells) if x["p"] <= 0.10 * (i + 1) / n] or [0])
for i, x in enumerate(cells):
    x["fdr_pass"] = i < k; x["confirmed"] = bool(i < k and x["oos_t"] > 1.5 and x["oos_pct"] > 0)
json.dump({"cells": n, "fdr_pass": k, "rows": cells}, open("results/scan_options.json", "w"), indent=1)
print("cells", n, "pass FDR", k, "confirmed", sum(x["confirmed"] for x in cells))
for x in cells[:16]:
    print(f"{x['sym']:9} {x['kind']:12} {x['detail']:26} IS t {x['is_t']:5.2f} {x['is_pct']:6.3f}% n{x['is_n']:4} | OOS t {x['oos_t']:5.2f} {x['oos_pct']:6.3f}% n{x['oos_n']:4} win {x['oos_win']*100:3.0f}% {'FDR' if x['fdr_pass'] else ''} {'CONFIRMED' if x['confirmed'] else ''}")
