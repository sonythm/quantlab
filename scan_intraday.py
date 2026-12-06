"""Discovery scan, index intraday (NIFTY, BANKNIFTY 1-min, 2021-05..2026-07): 30-minute buckets.
(a) seasonality: bucket x weekday, long or short; (b) conditional: bucket return sign predicted by the overnight gap,
the first bucket, the previous bucket, or the day-so-far. Cost 0.045% per round trip. t-stat on IS (<=2024-06),
Benjamini-Hochberg FDR 10% across ALL cells, OOS confirmation. Output results/scan_intraday.json"""
import json, numpy as np, pandas as pd
from scipy import stats
import fam_intraday as FI

COST, IS1 = FI.COST, "2024-06-30"
cells = []
for sym in ("NIFTY", "BANKNIFTY"):
    days, a, pc = FI.DATA[sym]
    o, c = a["open"], a["close"]
    d = pd.to_datetime(days); isin = np.asarray(d <= IS1); wd = np.asarray(d.dayofweek)
    B = [(k * 30, min(k * 30 + 30, 365)) for k in range(12)] + [(360, 365)]
    B = B[:12]
    ret = np.column_stack([c[:, e - 1] / o[:, s] - 1 for s, e in B])          # bucket returns
    gap = o[:, 0] / pc - 1
    sofar = np.column_stack([o[:, s] / o[:, 0] - 1 for s, e in B])
    def add(kind, k, extra, pos):
        pnl = pos * ret[:, k] - np.abs(pos) * COST
        m = (pos != 0) & np.isfinite(pnl)
        def tt(mask):
            x = pnl[m & mask]
            return (float(x.mean() / x.std() * np.sqrt(len(x))) if len(x) > 20 and x.std() > 0 else 0.0, float(x.mean() * 1e4) if len(x) else 0.0, int(len(x)))
        ti, mi, ni = tt(isin); to, mo, no = tt(~isin)
        h, mm = divmod(555 + B[k][0], 60)
        cells.append({"sym": sym, "kind": kind, "bucket": f"{h:02d}:{mm:02d}", "detail": extra, "is_t": ti, "is_bp": mi, "is_n": ni, "oos_t": to, "oos_bp": mo, "oos_n": no})
    for k in range(12):
        for w in range(5):
            for side in (1, -1):
                add("weekday", k, f"{'Mon Tue Wed Thu Fri'.split()[w]} {'long' if side > 0 else 'short'}", np.where(wd == w, side, 0))
        for nm, x in (("gap", gap), ("first30", ret[:, 0]), ("prev30", ret[:, k - 1] if k else gap), ("day_so_far", sofar[:, k])):
            if (nm == "first30" and k == 0) or (nm == "day_so_far" and k == 0):
                continue
            for mode in (1, -1):
                add("follow" if mode > 0 else "fade", k, nm, np.nan_to_num(np.sign(x)) * mode)
            big = np.abs(x) > np.nanstd(x[isin])
            for mode in (1, -1):
                add(("follow" if mode > 0 else "fade") + "_big", k, nm, np.where(big, np.nan_to_num(np.sign(x)) * mode, 0))
for c_ in cells:
    c_["p"] = float(1 - stats.norm.cdf(c_["is_t"]))
cells.sort(key=lambda x: x["p"]); n = len(cells)
k = max([i + 1 for i, x in enumerate(cells) if x["p"] <= 0.10 * (i + 1) / n] or [0])
for i, x in enumerate(cells):
    x["fdr_pass"] = i < k; x["confirmed"] = bool(i < k and x["oos_t"] > 1.5 and x["oos_bp"] > 0)
json.dump({"cells": n, "fdr_pass": k, "rows": cells[:60]}, open("results/scan_intraday.json", "w"), indent=1)
print("cells", n, "pass FDR", k, "confirmed", sum(x["confirmed"] for x in cells), "| OOS>0 among top20 IS:", sum(x["oos_bp"] > 0 for x in cells[:20]))
for x in cells[:12]:
    print(f"{x['sym']:9} {x['kind']:11} {x['bucket']} {x['detail']:12} IS t {x['is_t']:5.2f} {x['is_bp']:5.1f}bp n{x['is_n']:4} | OOS t {x['oos_t']:5.2f} {x['oos_bp']:5.1f}bp n{x['oos_n']:4} {'FDR' if x['fdr_pass'] else ''} {'CONFIRMED' if x['confirmed'] else ''}")
