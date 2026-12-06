"""Second outside review (2026-12-06) of fam_smid.py: re-test smid_all_xs_momentum with every flagged issue fixed.
  1. month-end: drop the final PARTIAL month (no fake rebalance on the last data day)
  2. glitch masking: >40% one-day prints are forward-filled for the SIGNAL (stock no longer drops out of rankings)
  3. drift: true buy-and-hold inside the month (weights drift with prices), costs on the ACTUAL turnover at rebalance
  4. neighbours enforced on a 4x4 grid (lookback 63/126/189/252 x top 15/20/25/30)
  5. variant with a regime filter: equal-weight universe index above its 200-day average (t-1), else cash
  6. circuit proxy: a stock whose next open gaps >= 4.8% either way is not tradable that rebalance
Benchmark: equal-weight tradable universe, simulated the same buy-and-hold way. OOS was seen before -> robustness only."""
import itertools, json, numpy as np, pandas as pd, ql
import fam_smid as F

A, AO, idx = F.A, F.AO, F.A.index
last = idx[-1]
me = sorted(d for d in F.me if not (d.year == last.year and d.month == last.month and d == last and last.day < 25))
Asig = F.P.pivot(index="date", columns="sym", values="a").reindex(idx).ffill(limit=5)   # unmasked, short ffill for signal
mom = lambda L, S=21: (Asig.shift(S) / Asig.shift(L) - 1).where(F.alive)
cost = (pd.Series(F.BASE_COST, index=A.columns) + F.tagrow.map(F.IMPACT).fillna(0.0025)).values
px_c = A.ffill().values; px_o = AO.ffill().values
gapnext = (AO.shift(-1) / A - 1).abs()                      # NOTE: used only to EXCLUDE trades, mirrors a 9:15 check
ret_eq = F.ret.where(F.alive)
uidx = (1 + ret_eq.mean(axis=1).fillna(0)).cumprod()
regime = (uidx > uidx.rolling(200).mean()).shift(1).fillna(True)
mepos = {d: i for i, d in enumerate(idx)}

def simulate(target_fn):
    """target_fn(d) -> pd.Series of weights decided at month-end close d; executed at next open."""
    n = len(idx); w = np.zeros(A.shape[1]); out = np.zeros(n)
    pending = None
    for t in range(1, n):
        r_gap = np.nan_to_num(px_o[t] / px_c[t - 1] - 1)
        r_in = np.nan_to_num(px_c[t] / px_o[t] - 1)
        day = 0.0
        g = (w * r_gap).sum(); day += g
        w = w * (1 + r_gap); tot = 1 + g
        w = w / tot if tot > 0 else w
        if pending is not None:                         # rebalance at today's open
            tc = (np.abs(pending - w) * cost / 2).sum()
            w = pending.copy(); day = (1 + day) * (1 - tc) - 1; pending = None
        i_ = (w * r_in).sum()
        day = (1 + day) * (1 + i_) - 1
        w = w * (1 + r_in); s = w.sum() + (1 - w.sum()) if True else 1
        cashw = 1 - (w / (1 + i_)).sum()
        w = w / (1 + i_)
        out[t] = day
        d = idx[t]
        if d in F.me and d in set(me):
            pending = target_fn(d)
    return pd.Series(out, index=idx)

MESET = set(me)
def tgt_momentum(L, n, use_regime=False, circuit=True):
    s_all = mom(L)
    def f(d):
        row = np.zeros(A.shape[1])
        if use_regime and not bool(regime.get(d, True)):
            return row
        ok = F.tradable.loc[d]
        if circuit:
            ok = ok & ~(gapnext.loc[d] >= 0.048).fillna(False)
        s = s_all.loc[d].where(ok).dropna()
        if len(s) >= 2 * n:
            pick = s.nlargest(n).index
            row[A.columns.get_indexer(pick)] = 1.0 / n
        return row
    return f

def tgt_bench(d):
    ok = F.tradable.loc[d]; row = np.zeros(A.shape[1]); k = np.where(ok.values)[0]
    if len(k): row[k] = 1.0 / len(k)
    return row

bench = simulate(tgt_bench)
axes = [[63, 126, 189, 252], [15, 20, 25, 30]]
out = {"bench_oos": ql.metrics(bench[bench.index >= F.SP.oos_start])}
for name, kw in (("fixed", {}), ("fixed_plus_regime", {"use_regime": True})):
    runs = {p: simulate(tgt_momentum(p[0], p[1], **kw)) for p in itertools.product(*axes)}
    # evaluate without writing a misleading second ledger line under the old family name
    res = ql.evaluate_family(f"smid_all_xs_momentum_review2_{name}", runs, F.SP, bench=bench,
                             neighbours=ql.neighbours_grid(axes), min_oos_obs=200)
    grid = {f"{p[0]}/{p[1]}": {"oos_sr": round(ql.metrics(r[r.index >= F.SP.oos_start])["sharpe"], 2),
                               "oos_cagr": round(ql.metrics(r[r.index >= F.SP.oos_start])["cagr"], 3),
                               "oos_mdd": round(ql.metrics(r[r.index >= F.SP.oos_start])["mdd"], 3),
                               "is_mdd": round(ql.metrics(r[r.index <= F.SP.is_end])["mdd"], 3),
                               "oos_active_ir": round(ql.metrics((r - bench)[r.index >= F.SP.oos_start])["sharpe"], 2)}
            for p, r in runs.items()}
    out[name] = {"verdict": res["verdict"], "checks": res["checks"], "best": res["best_params"], "dsr_is": res["dsr_is"],
                 "neighbour_median_active_oos": res["neighbour_oos_sharpe_median"], "grid": grid}
    print(name, res["verdict"], res["best_params"], json.dumps(res["checks"]), "neigh", round(res["neighbour_oos_sharpe_median"], 2), flush=True)
    print("  ", {k: (v["oos_sr"], v["oos_active_ir"], v["oos_mdd"]) for k, v in grid.items()}, flush=True)
json.dump(out, open("results/smid_review2.json", "w"), indent=1, default=float)
print("bench oos", out["bench_oos"]["sharpe"], out["bench_oos"]["cagr"])
