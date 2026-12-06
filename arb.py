"""Cash-and-carry arbitrage: buy spot, sell the next monthly future at the start of the series, hold to expiry (futures settle to spot).
Locked gross return = (F - S)/S at entry. Net = gross - costs. Compare annualised net with a ~6.5% risk-free alternative."""
import glob, numpy as np, pandas as pd
import paths
cols = ["DATE", "INSTRUMENT", "SYMBOL", "EXPIRY", "CLOSE", "OPEN_INT", "CONTRACTS"]
out = []
for f in sorted(glob.glob(f"{paths.TRADE}/fo_20*.csv")):
    for ch in pd.read_csv(f, usecols=cols, chunksize=1_000_000):
        out.append(ch[ch.INSTRUMENT.isin(["FUTIDX", "FUTSTK"])])
F = pd.concat(out); F["DATE"] = pd.to_datetime(F.DATE); F["EXPIRY"] = pd.to_datetime(F.EXPIRY)
P = pd.read_parquet("data/daily.parquet")
spot = P.pivot(index="date", columns="sym", values="c").sort_index()
spot = spot.rename(columns={"NIFTY-50": "NIFTY", "NIFTY-BANK": "BANKNIFTY"})
rows = []
for sym, g in F.groupby("SYMBOL"):
    if sym not in spot.columns: continue
    exps = sorted(g.EXPIRY.unique())
    for prev, e in zip(exps[:-1], exps[1:]):
        gg = g[(g.EXPIRY == e) & (g.DATE > prev)].sort_values("DATE")
        if gg.empty: continue
        r = gg.iloc[0]; d0 = r.DATE
        if (d0 - prev).days > 6: continue
        s0 = spot[sym].asof(d0); se = spot[sym].asof(e)
        if not np.isfinite(s0) or r.CLOSE <= 0 or (e - d0).days < 10: continue
        rows.append(dict(sym=sym, kind=r.INSTRUMENT, entry=d0, expiry=e, days=(e - d0).days, spot=s0, fut=r.CLOSE, oi=r.OPEN_INT, contracts=r.CONTRACTS,
                         gross=(r.CLOSE - s0) / s0, conv_err=(se - 0) and 0))
D = pd.DataFrame(rows); D["gross_ann"] = D.gross * 365 / D.days
D.to_parquet("results/arb_trades.parquet")
RF = 0.065
print("trades", len(D), "symbols", D.sym.nunique())
for label, cost in (("ideal cost 0.20%", 0.0020), ("realistic cost 0.40%", 0.0040)):
    D["net"] = D.gross - cost; D["net_ann"] = D.net * 365 / D.days
    print(f"\n== {label} ==")
    for kind, name in (("FUTIDX", "Index (NIFTY, BANKNIFTY)"), ("FUTSTK", "Stock futures (all)")):
        x = D[D.kind == kind]
        print(f"{name:26s} n={len(x):5d} mean gross ann {x.gross_ann.mean()*100:5.1f}%  mean net ann {x.net_ann.mean()*100:5.1f}%  vs rf {RF*100:.1f}%  excess {((x.net_ann.mean()-RF))*100:5.1f}%  share net>rf {((x.net_ann>RF).mean())*100:3.0f}%")
    s = D[D.kind == "FUTSTK"]
    for thr in (0.10, 0.12, 0.15, 0.20):
        t = s[s.gross_ann > thr]
        print(f"   stock fut, entry only if gross ann > {thr*100:.0f}%: n={len(t):5d} ({len(t)/len(s)*100:3.0f}% of months) mean net ann {t.net_ann.mean()*100:5.1f}% excess {(t.net_ann.mean()-RF)*100:5.1f}%")
    D["yr"] = D.entry.dt.year
    print("   by year, mean net ann (stock futures):", {int(y): round(float(v) * 100, 1) for y, v in s.assign(yr=s.entry.dt.year).groupby("yr").net_ann.mean().items()})
    print("   by year, index:", {int(y): round(float(v) * 100, 1) for y, v in D[D.kind == "FUTIDX"].assign(yr=lambda z: z.entry.dt.year).groupby("yr").net_ann.mean().items()})
