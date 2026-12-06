"""Upper-circuit catch-up rule (the SBAT paper-book rule, momentum_paper.catch_up) added to the small/mid momentum backtest.
Daily-data proxy (same convention as smid_plateau.py): a NEW name whose open gaps >= +4.9% over the previous close is
treated as locked at upper circuit and cannot be bought that day. Only buys of new names are affected (as in SBAT);
sells and top-ups of names already held fill at the open.
  (a) none     every buy fills at the open
  (b) skip     a blocked buy is not made; its money stays in cash until the next monthly rebalance
  (c) catchup  as (b), then retried at the open of the next 2 trading days: bought if that open is not itself a
               >= +4.9% gap and is <= 1.05 x the open of the missed day (the SBAT rule uses the 09:20 price)
Reference: review2 = the canonical fam_smid run (names whose next open gaps >= 4.8% either way are dropped at
selection and the next-ranked name is bought instead; it peeks at the 9:15 open, so it is not what SBAT does).
Selection for (a)-(c) does not look at the next open. Benchmark: equal-weight tradable universe, buy-and-hold, every
buy fills (not circuit-adjusted). Same universe, costs and split as fam_smid. OOS seen before -> robustness only.
Frozen SBAT rule: lookback 126, skip 21, top 30, monthly."""
import itertools, json, statistics, ql
import fam_smid as F

FROZEN = (126, 30)
OOS = F.SP.oos_start
bench = F.simulate(F.tgt_bench())
MODES = {"a_none": dict(circuit=False, buys="fill"), "b_skip": dict(circuit=False, buys="skip"),
         "c_skip_catchup": dict(circuit=False, buys="catchup"), "ref_review2_substitute": dict(circuit=True, buys="fill")}


def row(r):
    o, a = ql.metrics(r[r.index >= OOS]), ql.metrics((r - bench)[r.index >= OOS])
    return {"oos_sharpe": round(o["sharpe"], 2), "oos_cagr": round(o["cagr"], 3), "oos_mdd": round(o["mdd"], 3),
            "oos_active_ir": round(a["sharpe"], 2), "full_sharpe": round(ql.metrics(r)["sharpe"], 2), **r.attrs}


out = {"note": __doc__, "circuit_gap_proxy": F.CIRCUIT_GAP, "catch_up_days": 2, "catch_up_max_above_missed": 0.05,
       "frozen_rule": {"lookback": FROZEN[0], "skip": 21, "top": FROZEN[1], "rebalance": "monthly"},
       "bench_oos": {k: round(v, 3) for k, v in ql.metrics(bench[bench.index >= OOS]).items() if k in ("sharpe", "cagr", "mdd")},
       "grid": {}}
for p in itertools.product(*F.MOM_AXES):
    out["grid"][f"{p[0]}/{p[1]}"] = g = {}
    for m, kw in MODES.items():
        g[m] = row(F.simulate(F.tgt_momentum(p[0], p[1], circuit=kw["circuit"]), buys=kw["buys"]))
    print(p, {m: (v["oos_sharpe"], v["oos_cagr"], v["oos_active_ir"], v["blocked_oos"], v["caught_oos"]) for m, v in g.items()}, flush=True)
out["frozen"] = out["grid"][f"{FROZEN[0]}/{FROZEN[1]}"]
# grid summary per mode: median and range of OOS Sharpe / active IR, share of cells beating the benchmark
out["grid_summary"] = {}
for m in MODES:
    sr = sorted(v[m]["oos_sharpe"] for v in out["grid"].values()); ir = sorted(v[m]["oos_active_ir"] for v in out["grid"].values())
    out["grid_summary"][m] = {"oos_sharpe_median": round(statistics.median(sr), 2), "oos_active_ir_median": round(statistics.median(ir), 2), "oos_sharpe_range": [sr[0], sr[-1]],
                              "oos_active_ir_range": [ir[0], ir[-1]], "cells_active_ir>0": sum(x > 0 for x in ir),
                              "blocked_oos_total": sum(v[m]["blocked_oos"] for v in out["grid"].values()),
                              "caught_oos_total": sum(v[m]["caught_oos"] for v in out["grid"].values())}
json.dump(out, open("results/smid_circuit_catchup.json", "w"), indent=1, default=float)
print("bench", out["bench_oos"])
print("frozen", json.dumps(out["frozen"]))
print("summary", json.dumps(out["grid_summary"]))
