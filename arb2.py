"""Arbitrage re-done without any spot series: the future settles to spot at expiry, so the locked gross return is
(F at series start - F at its own expiry-day close) / F-at-expiry. Uses only the exchange F&O file (raw prices)."""
import glob, numpy as np, pandas as pd
import paths
cols = ["DATE", "INSTRUMENT", "SYMBOL", "EXPIRY", "CLOSE", "OPEN_INT", "CONTRACTS"]
out = []
for f in sorted(glob.glob(f"{paths.TRADE}/fo_20*.csv")):
    for ch in pd.read_csv(f, usecols=cols, chunksize=1_000_000):
        out.append(ch[ch.INSTRUMENT.isin(["FUTIDX", "FUTSTK"])])
F = pd.concat(out); F["DATE"] = pd.to_datetime(F.DATE); F["EXPIRY"] = pd.to_datetime(F.EXPIRY)
rows = []
for sym, g in F.groupby("SYMBOL"):
    exps = sorted(g.EXPIRY.unique())
    for prev, e in zip(exps[:-1], exps[1:]):
        gg = g[g.EXPIRY == e].sort_values("DATE")
        a = gg[gg.DATE > prev]
        fin = gg[gg.DATE == e]
        if a.empty or fin.empty: continue
        r = a.iloc[0]
        if (r.DATE - prev).days > 6 or (e - r.DATE).days < 10: continue
        rows.append(dict(sym=sym, kind=r.INSTRUMENT, entry=r.DATE, days=(e - r.DATE).days, fut0=r.CLOSE, fin=fin.CLOSE.iloc[0], oi=r.OPEN_INT))
D = pd.DataFrame(rows); D["gross"] = (D.fut0 - D.fin) / D.fin; D["ga"] = D.gross * 365 / D.days
D.to_parquet("results/arb2_trades.parquet"); RF = 0.065
print("series", len(D), "| |gross|>6%/month rows (still broken):", int((D.gross.abs() > 0.06).sum()))
D = D[D.gross.abs() <= 0.06]
for label, cost in (("ideal 0.20%", .002), ("realistic 0.40%", .004)):
    D["net"] = (D.gross - cost) * 365 / D.days
    print("\n", label)
    for k, nm in (("FUTIDX", "index"), ("FUTSTK", "stock futures")):
        x = D[D.kind == k]
        print(f"  {nm:14s} n={len(x):5d} gross ann mean {x.ga.mean()*100:5.1f}% median {x.ga.median()*100:5.1f}% | net ann mean {x.net.mean()*100:5.1f}% | excess over 6.5% {(x.net.mean()-RF)*100:5.1f}%")
    s = D[D.kind == "FUTSTK"]
    for thr in (0.10, 0.12, 0.15):
        t = s[s.ga > thr]
        print(f"    stock, enter only if gross ann>{thr*100:.0f}%: n={len(t)} ({len(t)/len(s)*100:.0f}%) net ann {t.net.mean()*100:5.1f}%")
    print("    by year (stock):", {int(y): round(float(v)*100, 1) for y, v in s.groupby(s.entry.dt.year).net.mean().items()})
print("INFY gross ann median by year:", {int(y): round(float(v)*100, 1) for y, v in D[D.sym == "INFY"].groupby(D[D.sym == "INFY"].entry.dt.year).ga.median().items()})
