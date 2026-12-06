"""quantlab core: metrics, costs, validation statistics, trial ledger.

Validation protocol (fixed before any test is run):
- Every strategy family is a grid of parameter sets. Every run is logged as a trial.
- Parameters are chosen on the IN-SAMPLE period only. The OUT-OF-SAMPLE period is
  never used to choose anything; it is only read once for the chosen parameters.
- All returns are net of realistic Indian costs (see COSTS).
- A strategy PASSES only if all of:
    1. OOS net Sharpe >= 0.8 and OOS CAGR > 0 and OOS CAGR > benchmark-free hurdle 6% (FD-like)
       for capital strategies (return on margin for intraday ones).
    2. In-sample Deflated Sharpe Ratio >= 0.90 given the number of trials in its family
       (Bailey & Lopez de Prado), i.e. the IS result is unlikely to be luck from searching.
    3. Neighbourhood stability: the median OOS Sharpe of the chosen set's parameter
       neighbours is > 0.5 (no isolated lucky spike).
    4. At least 30 OOS trades (or 18 OOS months for monthly strategies).
"""
from __future__ import annotations

import json
import math
import os
from dataclasses import dataclass
from datetime import datetime

import numpy as np
import pandas as pd
from scipy import stats

ROOT = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(ROOT, "results")
os.makedirs(RES, exist_ok=True)

# ---------------- costs (round trip, as a fraction of traded value) ----------------
COSTS = {
    # equity delivery: STT 0.1% x2, stamp 0.015% buy, exch+SEBI+GST ~0.0035% x2, DP ~0.02%, slippage 5 bps x2
    "equity_delivery": 0.0030,
    # equity intraday: STT 0.025% sell, exch, stamp 0.003%, brokerage ~0.03% capped, slippage 3 bps x2
    "equity_intraday": 0.0012,
    # index futures (NIFTY/BANKNIFTY): STT 0.02% sell (0.0125% before Oct-2024), exch 0.00173% x2,
    # stamp 0.002% buy, brokerage ₹40 on ~₹15L ~0.0027%, slippage ~1 tick each side (~0.004%)
    "index_futures": 0.00045,
}


def futures_cost(d):
    """Index-futures round trip by date: sell STT 0.02% -> 0.05% from 2026-04-01 (Budget 2026).
    d: one date (str / Timestamp) -> float, or a sequence / Index of dates -> numpy array."""
    if isinstance(d, (str, datetime)):
        return 0.00075 if str(d)[:10] >= "2026-04-01" else COSTS["index_futures"]
    return np.where(pd.to_datetime(pd.Index(d)) >= pd.Timestamp("2026-04-01"), 0.00075, COSTS["index_futures"])


def futures_stt_extra(d):
    """Extra round-trip cost from the 2026 futures STT rise (0 before 2026-04-01). Families that model futures
    with a flat cost add this, so their 2026 trades carry the new STT."""
    return futures_cost(d) - COSTS["index_futures"]


def option_cost_per_leg(premium_entry: float, premium_exit: float, d: str, qty_lot: int = 75, is_short: bool | None = None) -> float:
    """Rupee cost per 1 unit for one option leg round trip (sell then buy back, or buy then sell).
    STT on the SELL-side premium: 0.0625% until 2024-09-30, 0.1% to 2026-03-31, 0.15% from 2026-04-01
    (Budget 2026). is_short=True -> the sell is the entry; False -> the sell is the exit; None (old callers)
    -> the larger of the two (conservative: never below the true STT). Exchange 0.03503% of premium both
    sides, GST 18% on exchange+brokerage, stamp 0.003% on the buy, brokerage Rs 20/order,
    slippage max(0.5 pt, 0.5% of premium) per side."""
    stt_rate = 0.000625 if d < "2024-10-01" else (0.001 if d < "2026-04-01" else 0.0015)
    if is_short is None:
        sell, buy = max(premium_entry, premium_exit), min(premium_entry, premium_exit)
    else:
        sell, buy = (premium_entry, premium_exit) if is_short else (premium_exit, premium_entry)
    turnover = premium_entry + premium_exit
    stt = sell * stt_rate
    exch = turnover * 0.0003503
    brok = 40.0 / qty_lot
    gst = (exch + brok) * 0.18
    stamp = buy * 0.00003
    slip = max(0.5, 0.005 * premium_entry) + max(0.5, 0.005 * premium_exit)
    return stt + exch + brok + gst + stamp + slip


# ---------------- metrics ----------------

def metrics(r: pd.Series, periods: int = 252) -> dict:
    r = r.dropna()
    if len(r) < 5:
        return {"n": len(r), "sharpe": np.nan, "cagr": np.nan, "vol": np.nan, "mdd": np.nan, "calmar": np.nan, "total": np.nan, "t": np.nan, "hit": np.nan}
    eq = (1 + r).cumprod()
    years = len(r) / periods
    total = eq.iloc[-1] - 1
    cagr = eq.iloc[-1] ** (1 / years) - 1 if eq.iloc[-1] > 0 else -1.0
    vol = r.std() * math.sqrt(periods)
    sharpe = r.mean() / r.std() * math.sqrt(periods) if r.std() > 0 else np.nan
    mdd = (eq / eq.cummax() - 1).min()
    nz = r[r != 0]
    return {
        "n": int(len(r)),
        "sharpe": float(sharpe),
        "cagr": float(cagr),
        "vol": float(vol),
        "mdd": float(mdd),
        "calmar": float(cagr / abs(mdd)) if mdd < 0 else np.nan,
        "total": float(total),
        "t": float(r.mean() / r.std() * math.sqrt(len(r))) if r.std() > 0 else np.nan,
        "hit": float((nz > 0).mean()) if len(nz) else np.nan,
        "skew": float(stats.skew(r)),
        "kurt": float(stats.kurtosis(r, fisher=False)),
    }


def deflated_sharpe(sr_ann: float, n_obs: int, skew: float, kurt: float, trial_srs_ann: list[float], periods: int = 252) -> float:
    """Probability that the true Sharpe > 0 after accounting for the best-of-N selection
    (Bailey & Lopez de Prado 2014). Inputs annualised; converted to per-period."""
    if not trial_srs_ann or n_obs < 10 or not np.isfinite(sr_ann):
        return np.nan
    srs = np.array([s for s in trial_srs_ann if np.isfinite(s)]) / math.sqrt(periods)
    n = max(len(srs), 1)
    var = srs.var(ddof=1) if n > 1 else 0.0
    emc = 0.5772156649
    sr0 = math.sqrt(var) * ((1 - emc) * stats.norm.ppf(1 - 1 / n) + emc * stats.norm.ppf(1 - 1 / (n * math.e))) if n > 1 and var > 0 else 0.0
    sr = sr_ann / math.sqrt(periods)
    den = math.sqrt(max(1e-12, 1 - skew * sr + (kurt - 1) / 4 * sr * sr))
    return float(stats.norm.cdf((sr - sr0) * math.sqrt(n_obs - 1) / den))


# ---------------- ledger ----------------

@dataclass
class Split:
    is_end: str  # last in-sample date (inclusive)
    oos_start: str


def split_returns(r: pd.Series, sp: Split) -> tuple[pd.Series, pd.Series]:
    idx = r.index.astype(str).str[:10] if not isinstance(r.index, pd.DatetimeIndex) else r.index.strftime("%Y-%m-%d")
    return r[idx <= sp.is_end], r[idx >= sp.oos_start]


def evaluate_family(name: str, runs: dict[tuple, pd.Series], sp: Split, periods: int = 252, neighbours=None, min_oos_obs: int = 30, oos_trades: dict | None = None, bench: pd.Series | None = None) -> dict:
    """runs: params tuple -> daily (or per-period) net return series over the full window.
    Chooses the best IS Sharpe, reports its OOS, DSR, neighbour stability and a verdict."""
    rows = []
    for p, r in runs.items():
        ri, ro = split_returns(r, sp)
        mi, mo = metrics(ri, periods), metrics(ro, periods)
        row = {"params": p, "is": mi, "oos": mo}
        if bench is not None:
            a = (r - bench.reindex(r.index).fillna(0.0)).dropna()
            ai, ao = split_returns(a, sp)
            row["ais"], row["aoos"] = metrics(ai, periods), metrics(ao, periods)
            bi, bo = split_returns(bench.reindex(r.index).dropna(), sp)
            row["bench_oos"] = metrics(bo, periods)
        rows.append(row)
    key = "ais" if bench is not None else "is"
    is_srs = [x[key]["sharpe"] for x in rows]
    best = max(rows, key=lambda x: (x[key]["sharpe"] if np.isfinite(x[key]["sharpe"]) else -9))
    dsr = deflated_sharpe(best[key]["sharpe"], best[key]["n"], best[key].get("skew", 0), best[key].get("kurt", 3), is_srs, periods)
    neigh = []
    if neighbours:  # neighbours judged on the same basis as selection (active if benchmarked)
        keys = neighbours(best["params"], [x["params"] for x in rows])
        okey = "aoos" if bench is not None else "oos"
        neigh = [x[okey]["sharpe"] for x in rows if x["params"] in keys and x["params"] != best["params"]]
    neigh_med = float(np.nanmedian(neigh)) if neigh else np.nan
    o = best["oos"]
    n_trades = (oos_trades or {}).get(best["params"])
    checks = {}
    if bench is not None:
        ao = best["aoos"]
        excess = o["cagr"] - best["bench_oos"]["cagr"]
        checks["oos_excess_cagr_vs_bench>2%"] = bool(excess > 0.02)
        checks["oos_info_ratio>=0.4"] = bool(ao["sharpe"] >= 0.4)
    checks.update({
        "oos_sharpe>=0.8": bool(o["sharpe"] >= 0.8),
        "oos_cagr>6%": bool(o["cagr"] > 0.06),
        "is_dsr>=0.90": bool(dsr >= 0.90),
        "neighbours_oos_sharpe>0.5": bool(neigh_med > 0.5) if neigh else None,
        "enough_oos": bool((n_trades if n_trades is not None else o["n"]) >= min_oos_obs),
    })
    # A missing check is NOT a pass (review 2026-12-06): neighbours must be tested for a PASS.
    verdict = "PASS" if all(v is True for v in checks.values()) else ("FAIL" if any(v is False for v in checks.values()) else "INCOMPLETE")
    out = {
        "family": name, "trials": len(rows), "best_params": list(best["params"]), "is": best["is"], "oos": o, "dsr_is": dsr,
        "neighbour_oos_sharpe_median": neigh_med,
        "active_is": best.get("ais"), "active_oos": best.get("aoos"), "bench_oos": best.get("bench_oos"), "oos_trades": n_trades, "checks": checks, "verdict": verdict,
        "all": [{"params": list(x["params"]), "is_sharpe": x["is"]["sharpe"], "oos_sharpe": x["oos"]["sharpe"], "is_cagr": x["is"]["cagr"], "oos_cagr": x["oos"]["cagr"]} for x in rows],
        "at": datetime.now().isoformat(timespec="seconds"),
    }
    os.makedirs(os.path.join(RES, "returns"), exist_ok=True)
    pd.DataFrame({"r": runs[best["params"]]}).to_parquet(os.path.join(RES, "returns", f"{name}.parquet"))
    with open(os.path.join(RES, "ledger.jsonl"), "a", encoding="utf-8") as f:
        f.write(json.dumps({k: v for k, v in out.items() if k != "all"}, default=float) + "\n")
    with open(os.path.join(RES, f"{name}.json"), "w", encoding="utf-8") as f:
        json.dump(out, f, default=float, indent=1)
    return out


def neighbours_grid(grid_axes: list[list]):
    """Neighbour function for a full-factorial grid: params differing by one step on one axis."""
    pos = [{v: i for i, v in enumerate(ax)} for ax in grid_axes]

    def f(p, allp):
        out = set()
        for q in allp:
            diff = [abs(pos[i][p[i]] - pos[i][q[i]]) for i in range(len(p))]
            if sum(diff) == 1:
                out.add(q)
        return out
    return f


def show(res: dict) -> str:
    i, o = res["is"], res["oos"]
    return (f"{res['family']:<34} {res['verdict']:<4} trials={res['trials']:<4} best={res['best_params']} | "
            f"IS SR {i['sharpe']:.2f} CAGR {i['cagr']*100:5.1f}% MDD {i['mdd']*100:5.1f}% | "
            f"OOS SR {o['sharpe']:.2f} CAGR {o['cagr']*100:5.1f}% MDD {o['mdd']*100:5.1f}% | DSR {res['dsr_is']:.2f} neigh {res['neighbour_oos_sharpe_median']:.2f}"
            + (f" | vs bench OOS CAGR {res['bench_oos']['cagr']*100:.1f}% IR {res['active_oos']['sharpe']:.2f}" if res.get("bench_oos") else "")
            + ("" if res["verdict"] == "PASS" else "  failed: " + ",".join(k for k, v in res["checks"].items() if v is False)))


def ledger_latest(path: str | None = None) -> dict:
    """ledger.jsonl is an append-only audit trail; this returns the LATEST line per family."""
    out = {}
    with open(path or os.path.join(RES, "ledger.jsonl"), encoding="utf-8") as f:
        for line in f:
            if line.strip():
                r = json.loads(line)
                out[r["family"]] = r
    return out
