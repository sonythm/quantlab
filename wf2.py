import itertools, numpy as np, pandas as pd
import wf, ql
from wf import CAP, walk, vix, regimes, sh
import fam_overnight as FO

# ---------- step 3: overnight + high-VIX switch-off, re-tuned walk-forward
def overnight_runs(vixf):
    runs = {}
    v = vix()
    for sym in ("NIFTY-50", "NIFTY-BANK"):
        d = FO.idx_df(sym)
        vv = v.reindex(d.index.union(v.index)).ffill().reindex(d.index)
        pct = vv.rolling(250, min_periods=120).apply(lambda x: (x[-1] >= x).mean(), raw=True)
        for days_n, days in (("all", [0, 1, 2, 3, 4]), ("no_mon", [1, 2, 3, 4])):
            for flt, vthr in itertools.product(["none", "trend200", "trend100"], vixf):
                ok = d.dow.shift(1).isin(days)
                if flt == "trend200": ok &= d.c.shift(1) > d.ma200.shift(1)
                if flt == "trend100": ok &= d.c.shift(1) > d.ma100.shift(1)
                if vthr is not None: ok &= (pct.shift(1) < vthr)      # VIX percentile known at the prior close
                runs[(sym, days_n, flt, vthr)] = (d.gap * ok - ok * FO.COST).fillna(0.0)
    return runs

def report(name, r, picks):
    m = ql.metrics(r); f = pd.Series([p[3] for p in picks])
    print(f"{name:34s} {r.index.min().date()}..{r.index.max().date()} Sharpe {m['sharpe']:.2f} CAGR {m['cagr']*100:5.1f}% MDD {m['mdd']*100:6.1f}% folds+ {int((f>0).sum())}/{len(f)}")

print("== Step 3: overnight walk-forward, with and without a VIX switch-off ==")
base_r, bp = walk(overnight_runs([None]));            report("overnight (no VIX switch)", base_r, bp)
vx_r, vp = walk(overnight_runs([None, 0.66, 0.8]));   report("overnight (+VIX<p66/p80 option)", vx_r, vp)
fix_r, fp = walk({k: v for k, v in overnight_runs([0.8]).items()}); report("overnight (VIX<p80 fixed)", fix_r, fp)
pd.DataFrame(vp, columns=["test_start", "chosen", "train_sharpe", "test_sum"]).to_csv("results/wf_overnight_vix.csv", index=False)
n_vix = sum(1 for p in vp if p[1].endswith("0.66)") or p[1].endswith("0.8)"))
print("folds that chose a VIX switch:", n_vix, "of", len(vp))
common = base_r.index.intersection(vx_r.index)
d = (vx_r[common] - base_r[common])
print("mean daily diff (VIX - base): %.6f, t-stat %.2f" % (d.mean(), d.mean() / d.std() * np.sqrt(len(d))))

# ---------- step 4: fixed-rule regime blend of overnight and gap strategy
print("\n== Step 4: regime blend (overnight in calm up-markets, gap strategy otherwise) ==")
import fam_intraday as FI
FI.fam_gap()
gap_r, gp = walk(CAP["gap_fade_follow"]); report("gap_fade_follow (walk-forward)", gap_r, gp)
on_r = base_r
idx = gap_r.index.intersection(on_r.index)
R = regimes(idx)
calm_up = (R.trend == "up") & (R.vol != "high")
for name, w_on, w_gap in (("overnight only", calm_up | ~calm_up, None),):
    pass
bl = pd.DataFrame({"on": on_r[idx], "gap": gap_r[idx]})
rules = {
  "overnight alone":                bl.on,
  "gap alone":                      bl.gap,
  "50/50 always":                   0.5 * bl.on + 0.5 * bl.gap,
  "regime: overnight if calm-up else gap": np.where(calm_up, bl.on, bl.gap),
  "regime: overnight if calm-up else flat": np.where(calm_up, bl.on, 0.0),
}
for k, v in rules.items():
    r = pd.Series(v, index=idx); m = ql.metrics(r)
    print(f"{k:42s} Sharpe {m['sharpe']:.2f} CAGR {m['cagr']*100:5.1f}% MDD {m['mdd']*100:6.1f}%")
print("sample days:", len(idx), "calm-up days:", int(calm_up.sum()))
