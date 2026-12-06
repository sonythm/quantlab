"""Extract, for every NIFTY trading day, 1-minute OHLC of the nearest-expiry options at the strikes an
intraday option seller would use: ATM and +/-1%, +/-2%, +/-3% OTM, for entry times 09:20, 09:30, 10:00.
Output: data/opt_nifty.pkl  {day: {"expiry", "dte", "spot": {T: spot}, "atm": {T: strike}, "legs": {(strike, 'CE'|'PE'): ohlc[4,375]}}}
"""
import glob
import os
import pickle

import numpy as np
import pandas as pd
import paths

SYM = os.environ.get("SYM", "NIFTY")
STEP = 50 if SYM == "NIFTY" else 100
OPT = f"{paths.TRADE}/1min_clean/options/{SYM}"
IDX = f"{paths.TRADE}/1min_clean/index/{SYM}.parquet"
TS = [5, 15, 45]
OTM = [0.0, 0.01, 0.02, 0.03]
NMIN = 375

idx = pd.read_parquet(IDX, columns=["timestamp", "close"])
idx["d"] = idx.timestamp.dt.strftime("%Y-%m-%d")
idx["m"] = idx.timestamp.dt.hour * 60 + idx.timestamp.dt.minute - 555
idx = idx[(idx.m >= 0) & (idx.m < NMIN)]
spot_by_day = {d: g.set_index("m")["close"] for d, g in idx.groupby("d")}

files = sorted(glob.glob(os.path.join(OPT, "*.parquet")))
expiries = [os.path.basename(f)[:10] for f in files]
out = {}
prev = "0000"
for f, exp in zip(files, expiries):
    df = pd.read_parquet(f, columns=["timestamp", "open", "high", "low", "close", "strike", "option_type"])
    df["d"] = df.timestamp.dt.strftime("%Y-%m-%d")
    df = df[(df.d > prev) & (df.d <= exp)]
    df["m"] = df.timestamp.dt.hour * 60 + df.timestamp.dt.minute - 555
    df = df[(df.m >= 0) & (df.m < NMIN)]
    for d, g in df.groupby("d"):
        sp = spot_by_day.get(d)
        if sp is None or len(sp) < 300:
            continue
        sp = sp.reindex(range(NMIN)).ffill().bfill()
        rec = {"expiry": exp, "dte": int(np.busday_count(d, exp)), "spot": {}, "atm": {}, "legs": {}}
        want = set()
        for T in TS:
            s = float(sp.iloc[T - 1])
            atm = int(round(s / STEP) * STEP)
            rec["spot"][T], rec["atm"][T] = s, atm
            for k in OTM:
                want.add((int(round(s * (1 + k) / STEP) * STEP), "CE"))
                want.add((int(round(s * (1 - k) / STEP) * STEP), "PE"))
                if k == 0:
                    want.add((atm, "CE")); want.add((atm, "PE"))
        gg = g[g.set_index(["strike", "option_type"]).index.isin(list(want))]
        for (k, t), leg in gg.groupby(["strike", "option_type"]):
            a = np.full((4, NMIN), np.nan)
            mm = leg.m.values
            for j, c in enumerate(("open", "high", "low", "close")):
                a[j, mm] = leg[c].values
            cl = pd.Series(a[3]).ffill().values
            for j in range(3):
                a[j] = np.where(np.isnan(a[j]), cl, a[j])
            a[3] = cl
            rec["legs"][(int(k), t)] = a.astype(np.float32)
        out[d] = rec
    prev = exp
    print(exp, len(out), flush=True)
with open(f"data/opt_{SYM.lower()}.pkl", "wb") as fh:
    pickle.dump(out, fh)
print("days", len(out))
