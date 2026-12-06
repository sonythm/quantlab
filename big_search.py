"""Pre-registered large search (see PLAN_search.md). Daily long-only stock selection, ~100 large caps.
Stage 1 `search`: all trials on IS only, selection on ACTIVE return vs the equal-weight benchmark,
deflated Sharpe with the true trial count + White reality-check bootstrap, then the old OOS as a filter.
Writes results/big_search_survivors.json (max 3). Stage 2 `lockbox`: opens 2026-09-11.. once for those only.
Fixed before running: IS 2017-10-01..2022-12-31, OOS 2023-01-01..2026-09-10, lockbox after 2026-09-10."""
import itertools, json, sys
import numpy as np, pandas as pd
import ql
import paths

IS0, IS1, OOS0, OOS1 = "2017-10-01", "2022-12-31", "2023-01-01", "2026-09-10"
COST = ql.COSTS["equity_delivery"]
LOCK = f"{paths.SBAT}/seed_data/quantdesk_daily.parquet"


class Lab:
    def __init__(self, path, end=None):
        p = pd.read_parquet(path)
        if end:
            p = p[p.date <= end]
        C = p.pivot(index="date", columns="sym", values="c").sort_index()
        O = p.pivot(index="date", columns="sym", values="o").reindex(C.index)
        H = p.pivot(index="date", columns="sym", values="h").reindex(C.index)
        stk = [s for s in C.columns if not s.startswith(("NIFTY", "SENSEX", "INDIA"))]
        self.nifty = C[[c for c in C.columns if c.replace(" ", "-") == "NIFTY-50"][0]].ffill()
        self.C, self.O, self.H = C[stk], O[stk], H[stk]
        self.gap = (self.O / self.C.shift(1) - 1).fillna(0).clip(-0.5, 0.5)
        self.intra = (self.C / self.O - 1).fillna(0).clip(-0.5, 0.5)
        for s, d in (("SIEMENS", "2025-04-07"), ("VEDL", "2026-04-30")):
            if s in stk and pd.Timestamp(d) in C.index:
                self.gap.loc[pd.Timestamp(d), s] = 0.0
        self.alive = self.C.notna()
        idx = C.index
        s = pd.Series(idx, index=idx)
        self.reb = {"M": idx.isin(s.groupby([idx.year, idx.month]).max()),
                    "W": idx.isin(s.groupby([idx.isocalendar().year.values, idx.isocalendar().week.values]).max())}
        self.gate = {"none": None, "t100": (self.nifty > self.nifty.rolling(100).mean()), "t200": (self.nifty > self.nifty.rolling(200).mean())}
        self.sig = self._signals()
        ew = self.alive.astype(float); ew = ew.div(ew.sum(axis=1), axis=0)
        self.bench = self.run(ew.where(pd.Series(self.reb["M"], index=idx), np.nan).ffill().fillna(0))

    def _signals(self):
        C, a = self.C, self.alive
        rk = lambda x: x.where(a).rank(axis=1, pct=True)
        S = {}
        for L, sk in itertools.product((21, 63, 126, 252), (0, 21)):
            if L > sk:
                S[f"mom{L}_{sk}"] = rk(C.shift(sk) / C.shift(L) - 1)
        for L in (3, 5, 10):
            S[f"rev{L}"] = rk(-(C / C.shift(L) - 1))
        ret = C.pct_change()
        for L in (60, 120):
            S[f"lowvol{L}"] = rk(-ret.rolling(L, min_periods=int(L * .8)).std())
        S["high52"] = rk(C / self.H.rolling(252, min_periods=200).max())
        return S

    def run(self, W):
        w1, w2 = W.shift(1).fillna(0), W.shift(2).fillna(0)
        return (w2 * self.gap).sum(axis=1) + (w1 * self.intra).sum(axis=1) - (w1 - w2).abs().sum(axis=1) * COST / 2

    def trial(self, sig, n, reb, gate):
        sc = sum(self.sig[s] for s in sig) / len(sig)
        pick = (sc.rank(axis=1, ascending=False, method="first") <= n).astype(float)
        W = pick.div(pick.sum(axis=1).replace(0, np.nan), axis=0)
        W = W.where(pd.Series(self.reb[reb], index=W.index), np.nan).ffill().fillna(0)
        g = self.gate[gate]
        if g is not None:
            W = W.mul(g.astype(float), axis=0)
        return self.run(W)


def grid():
    names = list(Lab.__dict__) and None
    return None


def all_params(lab):
    sigs = [(s,) for s in lab.sig] + list(itertools.combinations(lab.sig, 2))
    return list(itertools.product(sigs, (10, 20, 30), ("W", "M"), ("none", "t100", "t200")))


def search():
    lab = Lab("data/daily.parquet", OOS1)
    P = all_params(lab)
    R = pd.DataFrame({i: lab.trial(*p) for i, p in enumerate(P)})
    A = R.sub(lab.bench, axis=0)                                  # active return vs equal weight
    ai, ao = A[IS0:IS1], A[OOS0:OOS1]
    sr = lambda x: x.mean() / x.std() * np.sqrt(252)
    is_sr, oos_sr = sr(ai), sr(ao)
    N = len(P)
    order = is_sr.sort_values(ascending=False).index
    # White reality check (stationary bootstrap, mean block 20d) on studentised IS active means
    rng = np.random.default_rng(7)
    X = ai.values; T = len(X); mu = X.mean(0); sd = X.std(0) + 1e-12
    stat = (np.sqrt(T) * mu / sd)
    mx = []
    for _ in range(1000):
        idx = np.empty(T, dtype=int); idx[0] = rng.integers(T)
        jump = rng.random(T) < 1 / 20
        for t in range(1, T):
            idx[t] = rng.integers(T) if jump[t] else (idx[t - 1] + 1) % T
        mx.append((np.sqrt(T) * (X[idx].mean(0) - mu) / sd).max())
    mx = np.array(mx)
    rows = []
    for i in order[:25]:
        m = ql.metrics(ai[i])
        dsr = ql.deflated_sharpe(m["sharpe"], m["n"], m["skew"], m["kurt"], list(is_sr.values))
        full_o = ql.metrics(R[i][OOS0:OOS1]); b_o = ql.metrics(lab.bench[OOS0:OOS1])
        rows.append({"params": [list(P[i][0]), *P[i][1:]], "is_ir": float(is_sr[i]), "dsr": dsr, "rc_p": float((mx >= stat[i]).mean()),
                     "oos_ir": float(oos_sr[i]), "oos_sharpe": full_o["sharpe"], "oos_cagr": full_o["cagr"], "bench_oos_cagr": b_o["cagr"], "oos_mdd": full_o["mdd"]})
    surv = [r for r in rows if r["dsr"] >= 0.95 and r["rc_p"] < 0.05 and r["oos_ir"] >= 0.4 and r["oos_cagr"] - r["bench_oos_cagr"] > 0.02][:3]
    out = {"trials": N, "is": [IS0, IS1], "oos": [OOS0, OOS1], "best_is_ir": float(is_sr.max()), "rc_p_best": float((mx >= stat.max()).mean()),
           "median_is_ir": float(is_sr.median()), "median_oos_ir": float(oos_sr.median()), "share_oos_ir_pos": float((oos_sr > 0).mean()),
           "is_oos_rank_corr": float(is_sr.corr(oos_sr, method="spearman")), "top25": rows, "survivors": surv}
    json.dump(out, open("results/big_search.json", "w"), indent=1)
    json.dump(surv, open("results/big_search_survivors.json", "w"), indent=1)
    print("trials", N, "best IS IR", round(out["best_is_ir"], 2), "reality-check p", out["rc_p_best"], "| median IS/OOS IR", round(out["median_is_ir"], 2), round(out["median_oos_ir"], 2),
          "| IS-OOS rank corr", round(out["is_oos_rank_corr"], 2))
    for r in rows[:10]:
        print(r["params"], "IS IR", round(r["is_ir"], 2), "DSR", round(r["dsr"], 2), "p", r["rc_p"], "| OOS IR", round(r["oos_ir"], 2), "CAGR", round(r["oos_cagr"] * 100, 1), "vs", round(r["bench_oos_cagr"] * 100, 1))
    print("SURVIVORS", len(surv), [s["params"] for s in surv])


def lockbox():
    surv = json.load(open("results/big_search_survivors.json"))
    if not surv:
        print("no survivors: the lockbox stays closed"); return
    lab = Lab(LOCK)
    for s in surv:
        r = lab.trial(tuple(s["params"][0]), *s["params"][1:])[pd.Timestamp(OOS1) + pd.Timedelta(days=1):]
        b = lab.bench[r.index[0]:]
        print(s["params"], "days", len(r), "return", round(((1 + r).prod() - 1) * 100, 2), "% vs bench", round(((1 + b).prod() - 1) * 100, 2), "% | Sharpe", round(ql.metrics(r)["sharpe"], 2))


if __name__ == "__main__":
    {"search": search, "lockbox": lockbox}[sys.argv[1]]()
