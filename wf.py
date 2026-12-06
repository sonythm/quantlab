"""Walk-forward + regime analysis. Re-tune on a rolling 2-year window, trade the next 63 days, repeat.
Runs of each family are captured by wrapping ql.evaluate_family."""
import json, gzip, sys
import numpy as np, pandas as pd
import ql
import paths

CAP = {}
_orig = ql.evaluate_family
def _cap(name, runs, *a, **k):
    CAP[name] = runs
    return _orig(name, runs, *a, **k)
ql.evaluate_family = _cap

TRAIN, TEST, MINACT = 504, 63, 30

def walk(runs, start=None):
    df = pd.DataFrame({k: v for k, v in runs.items()}).fillna(0.0).sort_index()
    out, picks = [], []
    i = TRAIN
    while i < len(df):
        tr, te = df.iloc[i - TRAIN:i], df.iloc[i:i + TEST]
        act = (tr != 0).sum()
        sr = (tr.mean() / tr.std() * np.sqrt(252)).where(act >= MINACT).replace([np.inf, -np.inf], np.nan)
        if sr.notna().any():
            best = sr.idxmax()
            out.append(te[best]); picks.append((str(te.index[0].date()), str(best), float(sr[best]), float(te[best].sum())))
        i += TEST
    r = pd.concat(out) if out else pd.Series(dtype=float)
    return r, picks

def vix():
    j = json.load(open(f"{paths.SBAT}/data/history_ext/NSE_INDIA_VIX.1d.json"))
    return pd.Series({pd.Timestamp(b["day"]): b["close"] for b in j["bars"]}).sort_index()

def regimes(idx):
    n = pd.read_parquet("data/daily.parquet").query("sym=='NIFTY-50'").set_index("date").sort_index().c
    v = vix().reindex(idx.union(vix().index)).ffill().reindex(idx).shift(1)
    pct = v.rolling(250, min_periods=120).apply(lambda x: (x[-1] >= x).mean(), raw=True)
    R = pd.DataFrame(index=idx)
    R["trend"] = np.where(n.reindex(idx).shift(1) > n.rolling(200).mean().reindex(idx).shift(1), "up", "down")
    R["vol"] = pd.cut(pct, [-0.01, 0.33, 0.66, 1.01], labels=["low", "mid", "high"]).astype(object).fillna("nan").astype(str)
    return R

def sh(r):
    r = r[r != 0] if (r != 0).sum() > 20 else r
    return float(r.mean() / r.std() * np.sqrt(252)) if len(r) > 20 and r.std() > 0 else float("nan")

def summarize(name, r, picks):
    m = ql.metrics(r)
    folds = pd.Series([p[3] for p in picks])
    print(f"{name:28s} WF OOS {r.index.min().date()}..{r.index.max().date()}  Sharpe {m['sharpe']:.2f}  CAGR {m['cagr']*100:5.1f}%  MDD {m['mdd']*100:5.1f}%  folds+ {int((folds>0).sum())}/{len(folds)}")
    R = regimes(r.index)
    for col in ("trend", "vol"):
        print("   ", col, {k: round(sh(r[R[col] == k]), 2) for k in sorted(R[col].unique()) if k != "nan"})

if __name__ == "__main__":
    import fam_overnight, fam_flow
    fam_overnight.fam_overnight()
    X = fam_flow.build(); fam_flow.fam_flow(X)
    for name in ("overnight_index", "fii_oi_flow"):
        r, picks = walk(CAP[name]); summarize(name, r, picks)
        pd.DataFrame(picks, columns=["test_start", "chosen", "train_sharpe", "test_sum"]).to_csv(f"results/wf_{name}.csv", index=False)
    # regime view of the existing best-of-family return series (full period, no re-tuning)
    import os
    print("\nBest-of-family return series by regime (in-sample + OOS pooled, for orientation only):")
    for f in sorted(os.listdir("results/returns")):
        if not f.endswith(".parquet"): continue
        r = pd.read_parquet(f"results/returns/{f}")["r"]; r.index = pd.to_datetime(r.index)
        R = regimes(r.index)
        row = {c: {k: round(sh(r[R[c] == k]), 2) for k in sorted(R[c].unique()) if k != "nan"} for c in ("trend", "vol")}
        print(f"{f[:-8]:34s} {row}")
