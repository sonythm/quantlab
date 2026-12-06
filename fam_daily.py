"""Daily-frequency strategy families on ~100 NSE large caps (2016-09 .. 2026-09) and NIFTY 50.

Execution model: signal from data up to the close of day t-1, traded at the OPEN of day t.
Portfolio return on day t = W[t-2]·overnight_gap_t + W[t-1]·intraday_t, costs on |W[t-1]-W[t-2]|.
Known bias: the stock list is today's large caps (survivorship) -> stock-picking results are flattered.
"""
from __future__ import annotations

import itertools
import sys

import numpy as np
import pandas as pd

import ql

SP = ql.Split(is_end="2022-12-31", oos_start="2023-01-01")
COST = ql.COSTS["equity_delivery"]
IDX_COST = ql.COSTS["index_futures"] + 0.0005  # ETF/futures rolling + tracking slack

p = pd.read_parquet("data/daily.parquet")
DEMERGERS = {("SIEMENS", "2025-04-07"), ("VEDL", "2026-04-30")}
C = p.pivot(index="date", columns="sym", values="c").sort_index()
O = p.pivot(index="date", columns="sym", values="o").reindex(C.index)
H = p.pivot(index="date", columns="sym", values="h").reindex(C.index)
L = p.pivot(index="date", columns="sym", values="l").reindex(C.index)
INDEX_SYMS = [s for s in C.columns if s in ("NIFTY-50", "NIFTY-BANK", "SENSEX")]
NIFTY = C["NIFTY-50"].dropna()
STK = [s for s in C.columns if s not in INDEX_SYMS and not s.startswith("INDIA")]
Cs, Os = C[STK], O[STK]
gap = (Os / Cs.shift(1) - 1)
intra = (Cs / Os - 1)
for s, d in DEMERGERS:
    if s in gap.columns and pd.Timestamp(d) in gap.index:
        gap.loc[pd.Timestamp(d), s] = 0.0
gap = gap.fillna(0.0).clip(-0.5, 0.5)
intra = intra.fillna(0.0).clip(-0.5, 0.5)
alive = Cs.notna()


def run_weights(W: pd.DataFrame, cost=COST) -> pd.Series:
    """W: target weights decided at close of each date (rows) -> net daily returns."""
    W = W.reindex(Cs.index).fillna(0.0)
    w1, w2 = W.shift(1).fillna(0.0), W.shift(2).fillna(0.0)
    gross = (w2 * gap).sum(axis=1) + (w1 * intra).sum(axis=1)
    turn = (w1 - w2).abs().sum(axis=1)
    return gross - turn * cost / 2


def _bench():
    global BENCH
    if BENCH is None:
        BENCH = run_weights(_ewm)
    return BENCH


def month_ends(idx):
    s = pd.Series(idx, index=idx)
    return set(s.groupby([idx.year, idx.month]).max())


MES = month_ends(Cs.index)
_ew = alive.astype(float)
_ew = _ew.div(_ew.sum(axis=1), axis=0)
_ewm = _ew.where(pd.Series(_ew.index.isin(list(MES)), index=_ew.index), np.nan).ffill()
nifty_trend = (NIFTY > NIFTY.rolling(200).mean()).reindex(Cs.index).ffill().fillna(False)


BENCH = None  # set after run_weights is defined


def topn_weights(score: pd.DataFrame, n: int, rebal_dates: set, filt: pd.Series | None = None, ascending=False) -> pd.DataFrame:
    W = pd.DataFrame(np.nan, index=score.index, columns=score.columns)
    for d in score.index:
        if d not in rebal_dates:
            continue
        s = score.loc[d].dropna()
        if filt is not None and not filt.get(d, True):
            W.loc[d] = 0.0
            continue
        pick = s.nsmallest(n) if ascending else s.nlargest(n)
        row = pd.Series(0.0, index=score.columns)
        if len(pick):
            row[pick.index] = 1.0 / len(pick)
        W.loc[d] = row
    return W.ffill().fillna(0.0)


def fam_xs_momentum():
    axes = [[63, 126, 189, 252], [0, 21], [5, 10, 20], ["none", "trend"]]
    runs = {}
    for L_, S_, N_, F_ in itertools.product(*axes):
        score = Cs.shift(S_) / Cs.shift(L_) - 1
        score = score.where(alive & Cs.shift(L_).notna())
        W = topn_weights(score, N_, MES, nifty_trend if F_ == "trend" else None)
        runs[(L_, S_, N_, F_)] = run_weights(W)
    return ql.evaluate_family("xs_momentum", runs, SP, neighbours=ql.neighbours_grid(axes), min_oos_obs=200, bench=_bench())


def fam_low_vol():
    axes = [[60, 120, 250], [10, 20, 30], ["none", "trend"]]
    ret = Cs.pct_change()
    runs = {}
    for V_, N_, F_ in itertools.product(*axes):
        vol = ret.rolling(V_, min_periods=int(V_ * 0.8)).std().where(alive)
        W = topn_weights(vol, N_, MES, nifty_trend if F_ == "trend" else None, ascending=True)
        runs[(V_, N_, F_)] = run_weights(W)
    return ql.evaluate_family("low_volatility", runs, SP, neighbours=ql.neighbours_grid(axes), min_oos_obs=200, bench=_bench())


def fam_st_reversal():
    axes = [[5, 10, 21], [5, 10, 20], [5, 10]]
    runs = {}
    idx = Cs.index
    for L_, N_, R_ in itertools.product(*axes):
        rebal = set(idx[::R_])
        score = (Cs / Cs.shift(L_) - 1).where(alive)
        W = topn_weights(score, N_, rebal, ascending=True)
        runs[(L_, N_, R_)] = run_weights(W)
    return ql.evaluate_family("short_term_reversal", runs, SP, neighbours=ql.neighbours_grid(axes), min_oos_obs=200, bench=_bench())


def fam_high52():
    axes = [[5, 10, 20], ["none", "trend"], [126, 252]]
    runs = {}
    for N_, F_, W_ in itertools.product(*axes):
        score = (Cs / Cs.rolling(W_, min_periods=int(W_ * 0.9)).max()).where(alive)
        W = topn_weights(score, N_, MES, nifty_trend if F_ == "trend" else None)
        runs[(N_, F_, W_)] = run_weights(W)
    return ql.evaluate_family("near_52w_high", runs, SP, neighbours=ql.neighbours_grid(axes), min_oos_obs=200, bench=_bench())


def rsi(close: pd.DataFrame, n: int) -> pd.DataFrame:
    d = close.diff()
    up = d.clip(lower=0).ewm(alpha=1 / n, adjust=False).mean()
    dn = (-d.clip(upper=0)).ewm(alpha=1 / n, adjust=False).mean()
    return 100 - 100 / (1 + up / dn.replace(0, np.nan))


def fam_rsi2_meanrev():
    """Connors-style: buy oversold stocks in long-term uptrends, sell on bounce. Max K slots, equal weight."""
    axes = [[5, 10, 15], [100, 200], [5, 10], [5, 10]]
    r2 = rsi(Cs, 2)
    runs, trades = {}, {}
    for TH, MA, EX, K in itertools.product(*axes):
        up = Cs > Cs.rolling(MA, min_periods=MA).mean()
        entry = (r2 < TH) & up & alive
        exit_ = Cs > Cs.rolling(EX).mean()
        held = pd.DataFrame(False, index=Cs.index, columns=Cs.columns)
        cur: dict[str, int] = {}
        ntr = 0
        E, X, R = entry.values, exit_.values, r2.values
        Hv = np.zeros_like(E, dtype=bool)
        cols = list(Cs.columns)
        for i in range(len(Cs.index)):
            for c in list(cur):
                j = cols.index(c)
                if X[i, j] or i - cur[c] >= 10:
                    del cur[c]
            if len(cur) < K:
                cand = np.where(E[i])[0]
                cand = [j for j in cand[np.argsort(R[i, cand])] if cols[j] not in cur]
                for j in cand[: K - len(cur)]:
                    cur[cols[j]] = i
                    ntr += 1
            for c in cur:
                Hv[i, cols.index(c)] = True
        W = pd.DataFrame(Hv, index=Cs.index, columns=Cs.columns).astype(float) / K
        r = run_weights(W)
        runs[(TH, MA, EX, K)] = r
        trades[(TH, MA, EX, K)] = int(ntr * (r.index >= SP.oos_start).mean())
    return ql.evaluate_family("rsi2_mean_reversion", runs, SP, neighbours=ql.neighbours_grid(axes), oos_trades=trades, bench=_bench())


def index_series(pos: pd.Series, cost=IDX_COST) -> pd.Series:
    """pos in [0,1] decided at close t; traded at next open; NIFTY open==prev close mostly for index, use close-close lag."""
    r = NIFTY.pct_change().fillna(0.0)
    pos = pos.reindex(NIFTY.index).fillna(0.0)
    w = pos.shift(1).fillna(0.0)
    return w * r - (w - w.shift(1).fillna(0.0)).abs() * (cost + ql.futures_stt_extra(r.index)) / 2   # + 2026 futures STT


def fam_index_trend():
    axes = [["sma", "dual", "tsmom"], [50, 100, 150, 200]]
    runs = {}
    for kind, n in itertools.product(*axes):
        if kind == "sma":
            pos = (NIFTY > NIFTY.rolling(n).mean()).astype(float)
        elif kind == "dual":
            pos = (NIFTY.rolling(n // 4).mean() > NIFTY.rolling(n).mean()).astype(float)
        else:
            pos = (NIFTY / NIFTY.shift(n) - 1 > 0).astype(float)
        runs[(kind, n)] = index_series(pos)
    return ql.evaluate_family("nifty_trend", runs, SP, neighbours=ql.neighbours_grid(axes), min_oos_obs=200)


def fam_turn_of_month():
    axes = [[1, 2, 3, 4], [2, 3, 4, 5]]
    idx = NIFTY.index
    s = pd.Series(range(len(idx)), index=idx)
    first = s.groupby([idx.year, idx.month]).transform("min")
    last = s.groupby([idx.year, idx.month]).transform("max")
    pos_from_start = s - first  # 0 = first day of month
    to_end = last - s  # 0 = last day
    runs = {}
    for B, A in itertools.product(*axes):
        # hold from close of the B-th last day (enter) through close of day A-1 of next month
        hold_on_day = (to_end < B - 1 + 1) | (pos_from_start < A)
        pos = hold_on_day.shift(-1).fillna(False).astype(float)  # decided the previous close
        runs[(B, A)] = index_series(pos)
    return ql.evaluate_family("nifty_turn_of_month", runs, SP, neighbours=ql.neighbours_grid(axes), min_oos_obs=200)


if __name__ == "__main__":
    fams = [fam_xs_momentum, fam_low_vol, fam_st_reversal, fam_high52, fam_rsi2_meanrev, fam_index_trend, fam_turn_of_month]
    only = sys.argv[1:] or [f.__name__ for f in fams]
    for f in fams:
        if f.__name__ in only:
            print(ql.show(f()), flush=True)
