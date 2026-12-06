"""Strategies that retail / forum traders commonly use, tested with the same gates:
(a) trend systems on NIFTY / BANKNIFTY futures: EMA cross, Donchian breakout, Supertrend, MACD (long-only or long/short)
(b) stat-arb pairs trading on liquid stocks, traded via stock futures."""
import itertools, numpy as np, pandas as pd
import ql
SP = ql.Split(is_end="2022-12-31", oos_start="2023-01-01")
SIDE = ql.COSTS["index_futures"] / 2 + 0.00005      # per side incl. a little extra slippage
P = pd.read_parquet("data/daily.parquet")

def idx(sym): return P[P.sym == sym].set_index("date").sort_index()

def ema(x, n): return x.ewm(span=n, adjust=False).mean()

def supertrend(d, n, m):
    h, l, c = d.h.values, d.l.values, d.c.values
    tr = np.maximum(h - l, np.maximum(abs(h - np.r_[c[0], c[:-1]]), abs(l - np.r_[c[0], c[:-1]])))
    atr = pd.Series(tr).rolling(n).mean().values
    hl2 = (h + l) / 2; ub, lb = hl2 + m * atr, hl2 - m * atr
    dirn = np.ones(len(c)); fub, flb = ub.copy(), lb.copy()
    for i in range(1, len(c)):
        if np.isnan(atr[i]): continue
        fub[i] = ub[i] if (ub[i] < fub[i-1] or c[i-1] > fub[i-1]) else fub[i-1]
        flb[i] = lb[i] if (lb[i] > flb[i-1] or c[i-1] < flb[i-1]) else flb[i-1]
        dirn[i] = 1 if c[i] > fub[i-1] else (-1 if c[i] < flb[i-1] else dirn[i-1])
    return pd.Series(np.where(np.isnan(atr), 0, dirn), index=d.index)

def donchian(d, n):
    up, dn = d.h.rolling(n).max().shift(1), d.l.rolling(n).min().shift(1)
    pos = pd.Series(0.0, index=d.index); cur = 0
    for i, (t, c) in enumerate(d.c.items()):
        if np.isfinite(up.iloc[i]) and c > up.iloc[i]: cur = 1
        elif np.isfinite(dn.iloc[i]) and c < dn.iloc[i]: cur = -1
        pos.iloc[i] = cur
    return pos

def run_pos(d, pos):
    """pos decided at close t; executed at open t+1. Per-side cost on each unit of position change."""
    prev = pos.shift(1).fillna(0)
    new = pos
    g_prev = d.o / d.c.shift(1) - 1               # night t -> t+1 open, still holding prev (indexed t+1)
    # day t+1: hold prev until open, then new
    p_prev = pos.shift(1).fillna(0); p_new = pos.shift(0)
    # align: row u uses decision from u-1 (new_dec) and prior holding (decision from u-2)
    dec = pos.shift(1).fillna(0); hold = pos.shift(2).fillna(0)
    gross = hold * (d.o / d.c.shift(1) - 1) + dec * (d.c / d.o - 1)
    cost = (dec - hold).abs() * (SIDE + ql.futures_stt_extra(d.index) / 2)   # + 2026 futures STT
    return (gross - cost).fillna(0.0), int(((dec - hold).abs() > 0).sum())

def fam_trend_systems():
    runs, trades = {}, {}
    for sym in ("NIFTY-50", "NIFTY-BANK"):
        d = idx(sym)
        sigs = {}
        for f, s in itertools.product([10, 20, 50], [50, 100, 200]):
            if f < s: sigs[("ema", f, s)] = np.sign(ema(d.c, f) - ema(d.c, s))
        for n in (20, 55, 100): sigs[("donchian", n, 0)] = donchian(d, n)
        for n, m in itertools.product([10, 14], [2, 3]): sigs[("supertrend", n, m)] = supertrend(d, n, m)
        macd = ema(d.c, 12) - ema(d.c, 26); sigs[("macd", 12, 26)] = np.sign(macd - ema(macd, 9))
        for k, sg in sigs.items():
            for side in ("long_only", "long_short"):
                pos = sg.clip(lower=0) if side == "long_only" else sg
                r, t = run_pos(d, pos)
                runs[(sym, k, side)] = r; trades[(sym, k, side)] = int(t * (r.index >= SP.oos_start).mean())
    return ql.evaluate_family("trend_systems_forum", runs, SP, oos_trades=trades, min_oos_obs=200)

# ---------------- (b) pairs
import fam_daily as FD
PAIR_COST = 0.0010   # per leg round trip (stock futures incl. slippage)

def fam_pairs():
    C = np.log(FD.Cs.where(FD.alive)).ffill(limit=3)
    liq = (FD.Cs * pd.read_parquet("data/daily.parquet").pivot(index="date", columns="sym", values="v").reindex(FD.Cs.index)[FD.STK]).rolling(126, min_periods=60).median()
    dates = C.index
    runs = {}
    for form, K, ez in itertools.product([252, 504], [10, 20], [1.5, 2.0]):
        pnl = pd.Series(0.0, index=dates)
        t0 = form
        while t0 < len(dates):
            t1 = min(t0 + 63, len(dates))
            win = C.iloc[t0 - form:t0]
            ok = win.columns[win.notna().all() & (liq.iloc[t0 - 1].rank(ascending=False) <= 70).reindex(win.columns).fillna(False)]
            if len(ok) < 10:
                t0 = t1; continue
            ret = win[ok].diff().dropna()
            cm = ret.corr().where(np.triu(np.ones((len(ok), len(ok))), 1) > 0).stack().sort_values(ascending=False)
            pairs = list(cm.index[:K])
            for a, b in pairs:
                beta = np.polyfit(win[b], win[a], 1)[0]
                sp = win[a] - beta * win[b]; mu, sd = sp.mean(), sp.std()
                fut = C.iloc[t0:t1]
                z = (fut[a] - beta * fut[b] - mu) / sd
                pos, cur = [], 0
                for zz in z.values:
                    if cur == 0 and abs(zz) > ez and abs(zz) < 4: cur = -np.sign(zz)
                    elif cur != 0 and (abs(zz) < 0.5 or abs(zz) > 4 or np.sign(zz) == cur): cur = 0
                    pos.append(cur)
                pos = pd.Series(pos, index=fut.index)
                dec, hold = pos.shift(1).fillna(0), pos.shift(2).fillna(0)
                spread_ret = fut[a].diff() - beta * fut[b].diff()   # log-return spread (approx, per unit of gross 1+beta)
                gross = dec * spread_ret / (1 + abs(beta))
                cost = (dec - hold).abs() * (PAIR_COST + ql.futures_stt_extra(fut.index)) * 2 / 2 / (1 + abs(beta))
                pnl.iloc[t0:t1] += ((gross - cost).fillna(0.0) / K).values
            t0 = t1
        runs[(form, K, ez)] = pnl
    return ql.evaluate_family("pairs_trading", runs, FD.SP, min_oos_obs=200)

if __name__ == "__main__":
    for f in (fam_trend_systems, fam_pairs):
        res = f(); print(ql.show(res))
        for a in sorted(res["all"], key=lambda x: -x["is_sharpe"])[:6]:
            print("  ", a["params"], f"IS SR {a['is_sharpe']:.2f} | OOS SR {a['oos_sharpe']:.2f} CAGR {a['oos_cagr']*100:.1f}%")
