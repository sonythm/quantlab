"""Same pre-registered search as big_search.py, on small+mid caps (fam_smid data, survivorship-biased universe).
Selection on ACTIVE return vs the equal-weight tradable benchmark of the same universe. IS 2017-10..2022-12,
OOS 2023-01..2026-12-04 (already seen for 4 families: no clean lockbox here, forward paper is the final test).
Extra honesty check: survivorship stress = drop the top 25% full-period winners from the universe and re-score."""
import itertools, json, numpy as np, pandas as pd
import fam_smid as F, ql

IS0, IS1, OOS0 = "2017-10-01", "2022-12-31", "2023-01-01"
A, idx = F.A, F.idx
isme = pd.Series(idx.isin(list(F.me)), index=idx)
s_ = pd.Series(idx, index=idx)
isw = pd.Series(idx.isin(s_.groupby([idx.isocalendar().year.values, idx.isocalendar().week.values]).max()), index=idx)
REB = {"M": isme, "W": isw}
import glob, os
nf = pd.read_parquet("data/daily.parquet").query("sym=='NIFTY-50'").set_index("date").c.reindex(idx).ffill()
GATE = {"none": None, "t100": nf > nf.rolling(100).mean(), "t200": nf > nf.rolling(200).mean()}


def signals(trad):
    rk = lambda x: x.where(trad).rank(axis=1, pct=True)
    S = {}
    for L, sk in itertools.product((21, 63, 126, 252), (0, 21)):
        if L > sk:
            S[f"mom{L}_{sk}"] = rk(A.shift(sk) / A.shift(L) - 1)
    for L in (3, 5, 10):
        S[f"rev{L}"] = rk(-(A / A.shift(L) - 1))
    ret = A.pct_change()
    for L in (60, 120):
        S[f"lowvol{L}"] = rk(-ret.rolling(L, min_periods=int(L * .8)).std())
    S["high52"] = rk(A / A.rolling(252, min_periods=200).max())
    return S


def ew(trad, reb):
    W = trad.astype(float); W = W.div(W.sum(axis=1).replace(0, np.nan), axis=0)
    return F.run(W.where(reb, np.nan).ffill().fillna(0))


def trial(S, sig, n, reb, gate):
    sc = sum(S[s] for s in sig) / len(sig)
    pick = (sc.rank(axis=1, ascending=False, method="first") <= n).astype(float)
    W = pick.div(pick.sum(axis=1).replace(0, np.nan), axis=0).where(REB[reb], np.nan).ffill().fillna(0)
    if GATE[gate] is not None:
        W = W.mul(GATE[gate].astype(float), axis=0)
    return F.run(W)


def main():
    S = signals(F.tradable)
    bench = ew(F.tradable, isme)
    sigs = [(s,) for s in S] + list(itertools.combinations(S, 2))
    P = list(itertools.product(sigs, (15, 30, 50), ("W", "M"), ("none", "t100", "t200")))
    R = pd.DataFrame({i: trial(S, *p) for i, p in enumerate(P)})
    Aret = R.sub(bench, axis=0)
    ai, ao = Aret[IS0:IS1], Aret[OOS0:]
    sr = lambda x: x.mean() / x.std() * np.sqrt(252)
    is_sr, oos_sr = sr(ai), sr(ao)
    rng = np.random.default_rng(7)
    X = ai.values; T = len(X); mu = X.mean(0); sd = X.std(0) + 1e-12; stat = np.sqrt(T) * mu / sd
    mx = []
    for _ in range(1000):
        ix = np.empty(T, dtype=int); ix[0] = rng.integers(T); jump = rng.random(T) < 1 / 20
        for t in range(1, T):
            ix[t] = rng.integers(T) if jump[t] else (ix[t - 1] + 1) % T
        mx.append((np.sqrt(T) * (X[ix].mean(0) - mu) / sd).max())
    mx = np.array(mx)
    # survivorship stress universe
    tot = (A.ffill().iloc[-1] / A.bfill().iloc[0]).rank(pct=True)
    trad2 = F.tradable.copy(); trad2.loc[:, tot[tot > 0.75].index] = False
    S2 = signals(trad2); bench2 = ew(trad2, isme)
    order = is_sr.sort_values(ascending=False).index
    rows = []
    for i in order[:15]:
        m = ql.metrics(ai[i]); dsr = ql.deflated_sharpe(m["sharpe"], m["n"], m["skew"], m["kurt"], list(is_sr.values))
        fo, bo = ql.metrics(R[i][OOS0:]), ql.metrics(bench[OOS0:])
        a2 = trial(S2, *P[i]) - bench2
        rows.append({"params": [list(P[i][0]), *P[i][1:]], "is_ir": float(is_sr[i]), "dsr": dsr, "rc_p": float((mx >= stat[i]).mean()), "oos_ir": float(oos_sr[i]),
                     "oos_cagr": fo["cagr"], "bench_oos_cagr": bo["cagr"], "oos_mdd": fo["mdd"], "stress_is_ir": float(sr(a2[IS0:IS1])), "stress_oos_ir": float(sr(a2[OOS0:]))})
    surv = [r for r in rows if r["dsr"] >= 0.95 and r["rc_p"] < 0.05 and r["oos_ir"] >= 0.4 and r["oos_cagr"] - r["bench_oos_cagr"] > 0.02 and r["stress_is_ir"] > 0.4 and r["stress_oos_ir"] > 0.4]
    out = {"trials": len(P), "best_is_ir": float(is_sr.max()), "rc_p_best": float((mx >= stat.max()).mean()), "median_is_ir": float(is_sr.median()), "median_oos_ir": float(oos_sr.median()),
           "is_oos_rank_corr": float(is_sr.corr(oos_sr, method="spearman")), "share_oos_pos_top50": float((oos_sr[order[:50]] > 0).mean()), "top": rows, "survivors": surv}
    json.dump(out, open("results/big_search_smid.json", "w"), indent=1)
    print({k: (round(v, 2) if isinstance(v, float) else v) for k, v in out.items() if k not in ("top", "survivors")})
    for r in rows:
        print(r["params"], "IS", round(r["is_ir"], 2), "DSR", round(r["dsr"], 2), "p", r["rc_p"], "| OOS IR", round(r["oos_ir"], 2), "CAGR", round(r["oos_cagr"] * 100, 1), "vs", round(r["bench_oos_cagr"] * 100, 1),
              "MDD", round(r["oos_mdd"] * 100), "| stress IS/OOS", round(r["stress_is_ir"], 2), round(r["stress_oos_ir"], 2))
    print("SURVIVORS", len(surv), [s["params"] for s in surv])


main()
