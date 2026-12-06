"""Flow / open-interest families for NIFTY index futures. Signals use data published by the close of day t
(NSE participant-wise OI + F&O bhavcopy OI); the trade is entered at day t+1 OPEN, so there is no look-ahead."""
import itertools, glob, io, sys
import numpy as np, pandas as pd
import ql

SP = ql.Split(is_end="2023-12-31", oos_start="2024-01-01")
COST = ql.COSTS["index_futures"] + 0.0001


def participants():
    rows = []
    for f in sorted(glob.glob("data/part/*.csv")):
        try:
            df = pd.read_csv(f, skiprows=1)
        except Exception:
            continue
        df.columns = [c.strip() for c in df.columns]
        df["Client Type"] = df["Client Type"].str.strip()
        d = pd.Timestamp(f[-14:-4])
        r = {"date": d}
        for who in ("FII", "DII", "Pro", "Client"):
            x = df[df["Client Type"] == who]
            if x.empty:
                continue
            x = x.iloc[0]
            fl, fs = x["Future Index Long"], x["Future Index Short"]
            cl, cs, pl, ps = x["Option Index Call Long"], x["Option Index Call Short"], x["Option Index Put Long"], x["Option Index Put Short"]
            r[f"{who}_fut"] = (fl - fs) / max(fl + fs, 1)
            r[f"{who}_fut_net"] = fl - fs
            r[f"{who}_opt"] = ((cl - cs) - (pl - ps)) / max(cl + cs + pl + ps, 1)   # bullish option positioning
        rows.append(r)
    return pd.DataFrame(rows).set_index("date").sort_index()


def build():
    P = participants()
    px = pd.read_parquet("data/daily.parquet").query("sym=='NIFTY-50'").set_index("date").sort_index()
    oi = pd.read_parquet("data/oi_daily.parquet").query("sym=='NIFTY'").set_index("date").sort_index()
    X = px[["o", "c"]].join(P).join(oi[["pcr_all", "pcr_near", "fut_oi", "fut_doi"]])
    X = X[X.index >= "2021-01-01"]
    ret = X.c.pct_change()
    X["buildup"] = np.sign(ret) * np.sign(X.fut_doi)           # +1 long buildup / short covering mix; sign agrees price & OI
    X["oi_chg_pct"] = X.fut_doi / X.fut_oi.shift(1)
    return X


FEATS = ["FII_fut", "FII_opt", "DII_fut", "Pro_fut", "Client_fut", "pcr_near", "pcr_all", "oi_chg_pct", "FII_fut_net"]


def fam_flow(X):
    runs, trades, axes = {}, {}, None
    nxt_oc = (X.c / X.o - 1)                     # day t+1 open->close, aligned to day t+1
    nxt_oo = (X.o.shift(-1) / X.o - 1)           # open t+1 -> open t+2 ... aligned to t+1 below
    cost = COST + ql.futures_stt_extra(X.index)          # + 2026 futures STT
    axes = [FEATS, ["level", "change5"], [60, 120, 250], [0.5, 1.0], ["follow", "fade"], ["oc", "oo"]]
    for f, how, w, th, mode, hold in itertools.product(*axes):
        s = X[f].astype(float)
        s = s.diff(5) if how == "change5" else s
        z = (s - s.rolling(w, min_periods=w // 2).mean()) / s.rolling(w, min_periods=w // 2).std()
        sig = np.where(z > th, 1, np.where(z < -th, -1, 0)) * (1 if mode == "follow" else -1)
        sig = pd.Series(sig, index=X.index).shift(1)           # known after day t, trade day t+1
        gross = nxt_oc if hold == "oc" else (X.o.shift(-1) / X.o - 1)
        r = (sig * gross - (sig.abs() * cost)).fillna(0.0)
        runs[(f, how, w, th, mode, hold)] = r
        trades[(f, how, w, th, mode, hold)] = int(sig.abs()[X.index >= SP.oos_start].sum())
    return ql.evaluate_family("fii_oi_flow", runs, SP, neighbours=ql.neighbours_grid(axes), oos_trades=trades, min_oos_obs=100)


if __name__ == "__main__":
    X = build()
    print(X.notna().mean().round(2).to_dict(), len(X), X.index.min(), X.index.max())
    res = fam_flow(X)
    print(ql.show(res))
    for a in sorted(res["all"], key=lambda x: -x["is_sharpe"])[:10]:
        print(a["params"], f"IS SR {a['is_sharpe']:.2f} | OOS SR {a['oos_sharpe']:.2f} CAGR {a['oos_cagr']*100:.1f}%")
