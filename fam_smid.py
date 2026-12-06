"""Small & mid-cap families (the capacity-constrained niche big funds can't use), with a LIQUIDITY filter and higher costs.
Universe: current Nifty Midcap150 + Smallcap250 constituents (Yahoo daily, adjusted) -> SURVIVORSHIP-BIASED upward, worse than large caps:
read every CAGR here as an upper bound; only comparisons vs the equal-weight benchmark of the SAME universe are meaningful.
Signals to t-1 close, trade at the next open; monthly rebalance; costs = delivery charges + impact (mid 0.10%, small 0.25% per round trip).
Liquidity: 126-day median traded value >= Rs 2 crore a day (a Rs 1L position is <0.1% of it)."""
import glob, itertools, json, os, numpy as np, pandas as pd, ql

meta = json.load(open("data/smid/meta.json")); TAG = dict(meta["syms"])
rows = []
for f in glob.glob("data/smid/yh/*.json"):
    s = os.path.basename(f)[:-5]
    try:
        r = json.load(open(f))["chart"]["result"][0]; q = r["indicators"]["quote"][0]; adj = r["indicators"]["adjclose"][0]["adjclose"]
    except Exception:
        continue
    d = pd.DataFrame({"date": pd.to_datetime(r["timestamp"], unit="s").tz_localize("UTC").tz_convert("Asia/Kolkata").normalize().tz_localize(None),
                      "o": q["open"], "c": q["close"], "v": q["volume"], "a": adj}).dropna(subset=["c", "a"])
    d = d[d.c > 0].drop_duplicates("date")
    k = d.a / d.c
    d["ao"] = d.o * k; d["sym"] = s
    rows.append(d[["date", "sym", "ao", "a", "v", "c"]])
P = pd.concat(rows)
A = P.pivot(index="date", columns="sym", values="a").sort_index()          # adjusted close
AO = P.pivot(index="date", columns="sym", values="ao").reindex(A.index)
V = P.pivot(index="date", columns="sym", values="v").reindex(A.index)
RAW = P.pivot(index="date", columns="sym", values="c").reindex(A.index)
A = A[A.index >= "2016-09-01"]; AO, V, RAW = AO.reindex(A.index), V.reindex(A.index), RAW.reindex(A.index)
alive = A.notna()
ret = A.pct_change()
glitch = ret.abs() > 0.4                                                   # bad prints / unadjusted corporate actions
A = A.mask(glitch); AO = AO.mask(glitch)
alive = A.notna()
gap = (AO / A.shift(1) - 1).clip(-0.4, 0.4).fillna(0.0)
intra = (A / AO - 1).clip(-0.4, 0.4).fillna(0.0)
liq = (RAW * V).rolling(126, min_periods=60).median()
tradable = alive & (liq >= 2e7)
tagrow = pd.Series({s: TAG.get(s, "?") for s in A.columns})
SP = ql.Split(is_end="2022-12-31", oos_start="2023-01-01")
BASE_COST = ql.COSTS["equity_delivery"]
IMPACT = {"MID": 0.0010, "SMALL": 0.0025}
idx = A.index
me = set(pd.Series(idx, index=idx).groupby([idx.year, idx.month]).max())

def topn(score, n, filt=None, ascending=False):
    W = pd.DataFrame(np.nan, index=idx, columns=A.columns)
    for d in idx:
        if d not in me: continue
        s = score.loc[d].where(tradable.loc[d]).dropna()
        row = pd.Series(0.0, index=A.columns)
        if len(s) >= n * 2 and (filt is None or bool(filt.get(d, True))):
            pick = s.nsmallest(n) if ascending else s.nlargest(n); row[pick.index] = 1.0 / len(pick)
        W.loc[d] = row
    return W.ffill().fillna(0.0)

def run(W, cost_extra=None):
    w1, w2 = W.shift(1).fillna(0), W.shift(2).fillna(0)
    gross = (w2 * gap).sum(axis=1) + (w1 * intra).sum(axis=1)
    c = pd.Series(BASE_COST, index=A.columns) + (tagrow.map(IMPACT).fillna(0.0025) if cost_extra is None else cost_extra)
    return gross - ((w1 - w2).abs() * c / 2).sum(axis=1)

def bench(sub):
    cols = [c for c in A.columns if sub(tagrow[c])]
    m = tradable[cols]
    W = pd.DataFrame(0.0, index=idx, columns=A.columns)
    for d in idx:
        if d in me:
            k = m.loc[d][m.loc[d]].index
            if len(k): W.loc[d, k] = 1.0 / len(k)
            else: W.loc[d] = np.nan
        else: W.loc[d] = np.nan
    return run(W.ffill().fillna(0.0))

def only(s, cols):
    s = s.copy()
    s.loc[:, ~s.columns.isin(cols)] = np.nan
    return s


def families(sub, label):
    cols = [c for c in A.columns if sub(tagrow[c])]
    sc = lambda x: x[cols].reindex(columns=A.columns)
    mom = lambda L, S=21: (A.shift(S) / A.shift(L) - 1).where(alive)
    vol = ret.rolling(120, min_periods=96).std().where(alive)
    b = bench(sub); runs_ = {}
    out = {}
    # 1 cross-sectional momentum
    runs = {}
    for L, n in itertools.product((126, 252), (10, 20, 30)):
        s = mom(L); s = s
        runs[(L, n)] = run(topn(only(s, cols), n))
    out["xs_momentum"] = ql.evaluate_family(f"smid_{label}_xs_momentum", runs, SP, bench=b, min_oos_obs=200)
    # 2 low volatility
    runs = {}
    for n in (10, 20, 30):
        s = (-vol)
        runs[(n,)] = run(topn(only(s, cols), n))
    out["low_vol"] = ql.evaluate_family(f"smid_{label}_low_vol", runs, SP, bench=b, min_oos_obs=200)
    # 3 ensemble momentum x low vol
    runs = {}
    ens = sum(mom(L).rank(axis=1, pct=True) for L in (126, 252)) / 2
    vr = vol.rank(axis=1, pct=True)
    for w, n in itertools.product((0.3, 0.5), (10, 20, 30)):
        s = (w * (1 - vr) + (1 - w) * ens)
        runs[(w, n)] = run(topn(only(s, cols), n))
    out["lowvol_momentum"] = ql.evaluate_family(f"smid_{label}_lowvol_momentum", runs, SP, bench=b, min_oos_obs=200)
    # 4 short-term reversal (monthly)
    runs = {}
    for L, n in itertools.product((5, 21), (10, 20, 30)):
        s = (A / A.shift(L) - 1).where(alive)
        runs[(L, n)] = run(topn(only(s, cols), n, ascending=True))
    out["reversal"] = ql.evaluate_family(f"smid_{label}_reversal", runs, SP, bench=b, min_oos_obs=200)
    return out, b

if __name__ == "__main__":
    print(len(A.columns), "symbols;", int(tradable.iloc[-1].sum()), "tradable now")
    for label, sub in (("mid", lambda t: t == "MID"), ("small", lambda t: t == "SMALL"), ("all", lambda t: True)):
        res, b = families(sub, label)
        bi, bo = ql.metrics(b[b.index <= "2022-12-31"]), ql.metrics(b[b.index > "2022-12-31"])
        print(f"== {label}: universe benchmark IS CAGR {bi['cagr']*100:.1f}% SR {bi['sharpe']:.2f} | OOS CAGR {bo['cagr']*100:.1f}% SR {bo['sharpe']:.2f}", flush=True)
        for k, r in res.items():
            print(ql.show(r), flush=True)
