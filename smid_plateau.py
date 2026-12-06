"""Reviewer request (2026-12-06): plateau check for smid_all_xs_momentum.
Grid lookback {63,126,189,252} x top-N {15,20,25,30,40}, same universe/costs/split as fam_smid.
Also: costs x2, and a circuit-freeze proxy (a stock whose next open gaps >= +4.9% cannot be bought that day;
one gapping <= -4.9% cannot be sold -> the trade is pushed one day later at that day's close).
OOS was already seen in earlier runs, so this is a ROBUSTNESS description, not a fresh test."""
import itertools, json, numpy as np, pandas as pd, ql
import fam_smid as F

cols = list(F.A.columns)
b = F.bench(lambda t: True)
mom = lambda L, S=21: (F.A.shift(S) / F.A.shift(L) - 1).where(F.alive)
axes = [[63, 126, 189, 252], [15, 20, 25, 30, 40]]
W = {p: F.topn(mom(p[0]), p[1]) for p in itertools.product(*axes)}

def run_circuit(Wt):
    # target weights decided at month end; executed next open. If the open gap is frozen
    # (>= +4.9% for a buy, <= -4.9% for a sell) keep yesterday's weight for that stock one more day.
    w1, w2 = Wt.shift(1).fillna(0), Wt.shift(2).fillna(0)
    frozen = ((w1 > w2) & (F.gap >= 0.049)) | ((w1 < w2) & (F.gap <= -0.049))
    w1 = w1.where(~frozen, w2)                      # trade misses day 1
    gross = (w2 * F.gap).sum(axis=1) + (w1 * F.intra).sum(axis=1)
    c = pd.Series(F.BASE_COST, index=F.A.columns) + F.tagrow.map(F.IMPACT).fillna(0.0025)
    return gross - ((w1 - w2).abs() * c / 2).sum(axis=1) - ((Wt.shift(1).fillna(0) - w1).abs() * c / 2).sum(axis=1) * 0

out = {}
for name, fn in (("base", lambda w: F.run(w)),
                 ("costs_x2", lambda w: F.run(w, cost_extra=2 * (F.tagrow.map(F.IMPACT).fillna(0.0025)) + F.BASE_COST)),
                 ("circuit_proxy", run_circuit)):
    runs = {p: fn(w) for p, w in W.items()}
    res = ql.evaluate_family(f"smid_all_xs_momentum_plateau_{name}", runs, F.SP, bench=b,
                             neighbours=ql.neighbours_grid(axes), min_oos_obs=200)
    grid = {f"{p[0]}d/top{p[1]}": round(ql.metrics(r[r.index >= F.SP.oos_start])["sharpe"], 2) for p, r in runs.items()}
    act = {f"{p[0]}d/top{p[1]}": round(ql.metrics((r - b)[r.index >= F.SP.oos_start])["sharpe"], 2) for p, r in runs.items()}
    out[name] = {"verdict": res.get("verdict"), "best": res.get("best_params"),
                 "neighbour_oos_sharpe_median": res.get("neighbour_oos_sharpe_median"),
                 "oos_sharpe_grid": grid, "oos_active_ir_grid": act,
                 "share_of_grid_beating_bench_oos": round(np.mean([v > 0 for v in act.values()]), 2)}
    print(name, json.dumps(out[name], default=str), flush=True)
json.dump(out, open("results/smid_plateau.json", "w"), indent=1, default=str)
