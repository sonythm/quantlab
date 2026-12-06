import numpy as np, pandas as pd
from scipy import stats
import fam_intraday as FI
SPLIT = "2024-06-30"
def tt(x): 
    x = pd.Series(x).dropna()
    return (x.mean()*1e4, stats.ttest_1samp(x, 0).statistic if len(x) > 3 else np.nan, len(x))
for sym in ("NIFTY", "BANKNIFTY"):
    days, a, pc = FI.DATA[sym]
    o, h, l, c = a["open"], a["high"], a["low"], a["close"]
    idx = pd.to_datetime(days)
    df = pd.DataFrame({"gap": o[:,0]/pc-1, "intra": c[:,-1]/o[:,0]-1, "first30": c[:,29]/o[:,0]-1, "mid": c[:,330]/c[:,29]-1,
                       "last45": c[:,-1]/c[:,329]-1, "ret": c[:,-1]/pc-1, "rng": (h.max(axis=1)-l.min(axis=1))/o[:,0]}, index=idx)
    df["prev"] = df.ret.shift(1); df["dow"] = idx.dayofweek
    df["is"] = idx <= SPLIT
    print("=====", sym, "(mean in bps, t-stat, n)  IS | OOS")
    def row(name, col, mask=None):
        m = np.ones(len(df), bool) if mask is None else mask
        i, o_ = df[m & df["is"]][col], df[m & ~df["is"]][col]
        a_, b_ = tt(i), tt(o_)
        print(f"{name:40s} IS {a_[0]:7.1f} t={a_[1]:5.1f} n={a_[2]:4d} | OOS {b_[0]:7.1f} t={b_[1]:5.1f} n={b_[2]:4d}")
    row("overnight gap (close->open)", "gap"); row("intraday (open->close)", "intra")
    for d, n in enumerate(["Mon","Tue","Wed","Thu","Fri"]): row(f"intraday on {n}", "intra", (df.dow==d).values)
    for d, n in enumerate(["Mon","Tue","Wed","Thu","Fri"]): row(f"gap on {n}", "gap", (df.dow==d).values)
    row("last45 after strong first30 (>+0.3%)", "last45", (df.first30>0.003).values); row("last45 after weak first30 (<-0.3%)", "last45", (df.first30<-0.003).values)
    row("mid-day after first30 up>0.3%", "mid", (df.first30>0.003).values); row("mid-day after first30 down<-0.3%", "mid", (df.first30<-0.003).values)
    row("intraday after gap up>0.5%", "intra", (df.gap>0.005).values); row("intraday after gap down<-0.5%", "intra", (df.gap<-0.005).values)
    row("next intraday after prev day<-1%", "intra", (df.prev<-0.01).values); row("next intraday after prev day>+1%", "intra", (df.prev>0.01).values)
    row("next gap after prev day<-1%", "gap", (df.prev<-0.01).values); row("next gap after prev day>+1%", "gap", (df.prev>0.01).values)
    print("range%% mean IS %.2f OOS %.2f" % (df[df['is']].rng.mean()*100, df[~df['is']].rng.mean()*100))
