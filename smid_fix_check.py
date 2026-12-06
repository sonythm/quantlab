"""Second outside review (2026-12-06) of fam_smid.py: re-test smid_all_xs_momentum with every flagged issue fixed.
  1. month-end: drop the final PARTIAL month (no fake rebalance on the last data day)
  2. glitch masking: >40% one-day prints are forward-filled for the SIGNAL (stock no longer drops out of rankings)
  3. drift: true buy-and-hold inside the month (weights drift with prices), costs on the ACTUAL turnover at rebalance
  4. neighbours enforced on a 4x4 grid (lookback 63/126/189/252 x top 15/20/25/30)
  5. variant with a regime filter: equal-weight universe index above its 200-day average (t-1), else cash
  6. circuit proxy: a stock whose next open gaps >= 4.8% either way is not tradable that rebalance
The simulation itself now lives in fam_smid.py (simulate / tgt_momentum / tgt_bench), so fam_smid.py reproduces
the "fixed" result as smid_all_xs_momentum; this script adds the regime variant and writes smid_review2.json.
Benchmark: equal-weight tradable universe, simulated the same buy-and-hold way. OOS was seen before -> robustness only."""
import itertools, json, numpy as np, pandas as pd, ql
import fam_smid as F

ret_eq = F.ret.where(F.alive)
uidx = (1 + ret_eq.mean(axis=1).fillna(0)).cumprod()
regime = (uidx > uidx.rolling(200).mean()).shift(1).fillna(True)

bench = F.simulate(F.tgt_bench())
axes = F.MOM_AXES
out = {"bench_oos": ql.metrics(bench[bench.index >= F.SP.oos_start])}
for name, kw in (("fixed", {}), ("fixed_plus_regime", {"filt": regime})):
    runs = {p: F.simulate(F.tgt_momentum(p[0], p[1], **kw)) for p in itertools.product(*axes)}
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
