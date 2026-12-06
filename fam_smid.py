"""Small & mid-cap families (the capacity-constrained niche big funds can't use), with a LIQUIDITY filter and higher costs.
Universe: current Nifty Midcap150 + Smallcap250 constituents (Yahoo daily, adjusted) -> SURVIVORSHIP-BIASED upward, worse than large caps:
read every CAGR here as an upper bound; only comparisons vs the equal-weight benchmark of the SAME universe are meaningful.
Signals to t-1 close, trade at the next open; monthly rebalance; costs = delivery charges + impact (mid 0.10%, small 0.25% per round trip).
Momentum uses the corrected simulation below (simulate / tgt_momentum: buy-and-hold drift, 4x4 neighbour grid); the
other families still use the simpler daily-reset run().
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


# ---------------- corrected momentum backtest (second outside review, 2026-12-06) ----------------
# 1. the final PARTIAL month is not a month-end (no fake rebalance on the last data day)
# 2. the signal uses UNMASKED prices (short forward-fill), so a >40% bad print no longer drops a stock from
#    the ranking; returns still use the masked series
# 3. true buy-and-hold inside the month (weights drift with prices); costs on the ACTUAL turnover at rebalance
# 4. a stock whose next open gaps >= 4.8% either way is skipped at selection (circuit proxy, a 9:15 check)
# 5. 4x4 neighbour grid: lookback 63/126/189/252 days x top 15/20/25/30 (skip 21 days)
MOM_AXES = [[63, 126, 189, 252], [15, 20, 25, 30]]
ME_FULL = {d for d in me if not (d == idx[-1] and d.day < 25)}
Asig = P.pivot(index="date", columns="sym", values="a").reindex(idx).ffill(limit=5)
mom_sig = lambda L, S=21: (Asig.shift(S) / Asig.shift(L) - 1).where(alive)
COST_VEC = (pd.Series(BASE_COST, index=A.columns) + tagrow.map(IMPACT).fillna(0.0025)).values
PX_C, PX_O = A.ffill().values, AO.ffill().values
GAPNEXT = (AO.shift(-1) / A - 1).abs()       # used only to EXCLUDE trades, mirrors a 9:15 check
CIRCUIT_GAP = 0.049                          # gap-up open >= +4.9% = locked at upper circuit (smid_plateau.py convention)


def simulate(target_fn, buys="fill", catch_days=2, catch_max=0.05):
    """target_fn(d) -> weights decided at month-end close d, executed at the next open; buy-and-hold in between.
    buys: "fill"  every buy fills at the open;
          "skip"  a NEW name whose open gaps >= +4.9% (upper-circuit proxy) is not bought, its money stays in cash
                  until the next rebalance;
          "catchup" as skip, then retried at the open of the next catch_days days: bought (target weight, capped by
                  cash) if that open is not itself a >= +4.9% gap and is <= (1 + catch_max) x the missed day's open.
    Returns daily returns; .attrs holds the blocked / caught counts (all and OOS)."""
    n = len(idx); w = np.zeros(A.shape[1]); out = np.zeros(n)
    pending, retry = None, []
    blocked, caught = np.zeros(n, int), np.zeros(n, int)
    for t in range(1, n):
        r_gap = np.nan_to_num(PX_O[t] / PX_C[t - 1] - 1)
        r_in = np.nan_to_num(PX_C[t] / PX_O[t] - 1)
        g = (w * r_gap).sum(); day = g
        w = w * (1 + r_gap); w = w / (1 + g) if 1 + g > 0 else w
        if pending is not None:                         # rebalance at today's open
            new = pending.copy(); retry = []
            if buys != "fill":
                lock = (new > 0) & (w <= 0) & (r_gap >= CIRCUIT_GAP)
                blocked[t] = lock.sum()
                if buys == "catchup":
                    retry = [[j, PX_O[t][j], new[j], catch_days] for j in np.where(lock)[0]]
                new[lock] = 0.0
            tc = (np.abs(new - w) * COST_VEC / 2).sum()
            w = new; day = (1 + day) * (1 - tc) - 1; pending = None
        elif retry:                                     # catch-up tries at today's open
            keep = []
            for x in retry:
                j, ref, tw, left = x
                if r_gap[j] < CIRCUIT_GAP and PX_O[t][j] <= ref * (1 + catch_max) and w[j] <= 0:
                    buy = min(tw, max(0.0, 1 - w.sum()))
                    w[j] += buy; day = (1 + day) * (1 - buy * COST_VEC[j] / 2) - 1; caught[t] += 1
                elif left > 1:
                    keep.append([j, ref, tw, left - 1])
            retry = keep
        i_ = (w * r_in).sum()
        day = (1 + day) * (1 + i_) - 1
        w = w * (1 + r_in) / (1 + i_)
        out[t] = day
        if idx[t] in ME_FULL:
            pending = target_fn(idx[t])
    r = pd.Series(out, index=idx)
    oos = idx >= SP.oos_start
    r.attrs = {"blocked": int(blocked.sum()), "caught": int(caught.sum()),
               "blocked_oos": int(blocked[oos].sum()), "caught_oos": int(caught[oos].sum())}
    return r


def _colmask(cols):
    return np.ones(A.shape[1], bool) if cols is None else A.columns.isin(cols)


def tgt_momentum(L, n, cols=None, filt=None, circuit=True, skip=21):
    """Top-n by L-day momentum (skipping the last `skip` days) among tradable names of `cols`; filt: optional
    date -> bool regime series (False = all cash); circuit: drop names whose next open gaps >= 4.8% either way."""
    s_all, m = mom_sig(L, skip), _colmask(cols)
    def f(d):
        row = np.zeros(A.shape[1])
        if filt is not None and not bool(filt.get(d, True)):
            return row
        ok = tradable.loc[d] & m
        if circuit:
            ok = ok & ~(GAPNEXT.loc[d] >= 0.048).fillna(False)
        s = s_all.loc[d].where(ok).dropna()
        if len(s) >= 2 * n:
            row[A.columns.get_indexer(s.nlargest(n).index)] = 1.0 / n
        return row
    return f


def tgt_bench(cols=None):
    """Equal weight over the tradable names of `cols`."""
    m = _colmask(cols)
    def f(d):
        k = np.where((tradable.loc[d] & m).values)[0]; row = np.zeros(A.shape[1])
        if len(k): row[k] = 1.0 / len(k)
        return row
    return f


def families(sub, label):
    cols = [c for c in A.columns if sub(tagrow[c])]
    mom = lambda L, S=21: (A.shift(S) / A.shift(L) - 1).where(alive)      # used by the ensemble family below
    vol = ret.rolling(120, min_periods=96).std().where(alive)
    b = bench(sub); runs_ = {}
    out = {}
    # 1 cross-sectional momentum: the corrected buy-and-hold simulation (second review), 4x4 neighbour grid,
    #   judged against the equal-weight benchmark of the same sub-universe simulated the same way
    bh = simulate(tgt_bench(cols))
    runs = {p: simulate(tgt_momentum(p[0], p[1], cols)) for p in itertools.product(*MOM_AXES)}
    out["xs_momentum"] = ql.evaluate_family(f"smid_{label}_xs_momentum", runs, SP, bench=bh,
                                            neighbours=ql.neighbours_grid(MOM_AXES), min_oos_obs=200)
    # 2 low volatility
    runs = {}
    for n in (10, 20, 30):
        s = (-vol)
        runs[(n,)] = run(topn(only(s, cols), n))
    out["low_vol"] = ql.evaluate_family(f"smid_{label}_low_vol", runs, SP, bench=b, neighbours=ql.neighbours_grid([[10, 20, 30]]), min_oos_obs=200)
    # 3 ensemble momentum x low vol
    runs = {}
    ens = sum(mom(L).rank(axis=1, pct=True) for L in (126, 252)) / 2
    vr = vol.rank(axis=1, pct=True)
    for w, n in itertools.product((0.3, 0.5), (10, 20, 30)):
        s = (w * (1 - vr) + (1 - w) * ens)
        runs[(w, n)] = run(topn(only(s, cols), n))
    out["lowvol_momentum"] = ql.evaluate_family(f"smid_{label}_lowvol_momentum", runs, SP, bench=b,
                                                neighbours=ql.neighbours_grid([[0.3, 0.5], [10, 20, 30]]), min_oos_obs=200)
    # 4 short-term reversal (monthly)
    runs = {}
    for L, n in itertools.product((5, 21), (10, 20, 30)):
        s = (A / A.shift(L) - 1).where(alive)
        runs[(L, n)] = run(topn(only(s, cols), n, ascending=True))
    out["reversal"] = ql.evaluate_family(f"smid_{label}_reversal", runs, SP, bench=b,
                                         neighbours=ql.neighbours_grid([[5, 21], [10, 20, 30]]), min_oos_obs=200)
    return out, b

if __name__ == "__main__":
    print(len(A.columns), "symbols;", int(tradable.iloc[-1].sum()), "tradable now")
    for label, sub in (("mid", lambda t: t == "MID"), ("small", lambda t: t == "SMALL"), ("all", lambda t: True)):
        res, b = families(sub, label)
        bi, bo = ql.metrics(b[b.index <= "2022-12-31"]), ql.metrics(b[b.index > "2022-12-31"])
        print(f"== {label}: universe benchmark IS CAGR {bi['cagr']*100:.1f}% SR {bi['sharpe']:.2f} | OOS CAGR {bo['cagr']*100:.1f}% SR {bo['sharpe']:.2f}", flush=True)
        for k, r in res.items():
            print(ql.show(r), flush=True)
