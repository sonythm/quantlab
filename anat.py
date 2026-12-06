"""Anatomy of NIFTY / BANKNIFTY intraday returns: where does movement and any drift live, and how big a gross edge is needed to beat costs?"""
import numpy as np, pandas as pd
import fam_intraday as FI
SPLIT = "2024-07-01"
for sym in ("NIFTY", "BANKNIFTY"):
    days, a, pc = FI.DATA[sym]; c, o = a["close"], a["open"]
    idx = pd.to_datetime(days); oos = idx >= SPLIT
    print(f"\n=== {sym}: {len(days)} days ({(~oos).sum()} in-sample, {oos.sum()} out-of-sample) ===")
    # 30-minute buckets: mean return in bp, abs move, t-stat, IS vs OOS
    rows = []
    for b in range(0, 375, 30):
        r = (c[:, min(b + 29, 374)] / np.where(b == 0, o[:, 0], c[:, b - 1]) - 1) * 1e4
        r = np.nan_to_num(r)
        rows.append((f"{9*60+15+b:d}"[:0] + f"{(555+b)//60:02d}:{(555+b)%60:02d}", r[~oos].mean(), r[oos].mean(), np.abs(r).mean(), r[~oos].mean() / (r[~oos].std() / np.sqrt((~oos).sum())), r[oos].mean() / (r[oos].std() / np.sqrt(oos.sum()))))
    print("bucket   IS mean bp  OOS mean bp  avg|move| bp   IS t   OOS t")
    for t in rows: print(f"{t[0]}   {t[1]:7.2f}   {t[2]:8.2f}   {t[3]:9.1f}   {t[4]:5.1f}  {t[5]:5.1f}")
    # autocorrelation of 30-min returns (continuation vs reversal)
    R = np.nan_to_num(np.array([(c[:, min(b + 29, 374)] / np.where(b == 0, o[:, 0], c[:, b - 1]) - 1) for b in range(0, 375, 30)]).T)
    for nm, m in (("IS", ~oos), ("OOS", oos)):
        x = R[m]; ac = np.mean([np.corrcoef(x[:, i], x[:, i + 1])[0, 1] for i in range(x.shape[1] - 1)])
        print(f"mean lag-1 autocorrelation of 30-min returns {nm}: {ac:+.3f}")
    fh = R[:, 0]; rest = R[:, 1:].sum(axis=1)
    for nm, m in (("IS", ~oos), ("OOS", oos)):
        print(f"corr(first 30 min, rest of day) {nm}: {np.corrcoef(fh[m], rest[m])[0,1]:+.3f}   corr(overnight gap, day) {nm}: {np.corrcoef(np.nan_to_num(o[m,0]/pc[m]-1), np.nan_to_num(c[m,-1]/o[m,0]-1))[0,1]:+.3f}")
    dr = np.nan_to_num(c[:, -1] / o[:, 0] - 1) * 1e4
    print(f"daily open->close: mean {dr.mean():.1f} bp, sd {dr.std():.0f} bp; round-trip cost {FI.COST*1e4:.1f} bp => a signal must beat {FI.COST*1e4:.1f} bp per trade, i.e. needs an edge of ~{FI.COST/ (dr.std()/1e4)*100:.0f}% of one daily sd")
