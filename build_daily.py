"""Build one tidy daily panel from sbat's Kite history (10 yr daily, ~100 NSE large caps + indices + VIX)."""
import gzip, json, glob, os
import pandas as pd
import paths

SRC = f"{paths.SBAT}/data/history"
rows = []
for f in sorted(glob.glob(os.path.join(SRC, "*.1d.jsonl.gz"))):
    sym = os.path.basename(f).replace(".1d.jsonl.gz", "").split("_", 1)[1]
    with gzip.open(f, "rt") as fh:
        first = fh.readline()
        if first.startswith("version https://git-lfs"):
            print("LFS pointer, skipped", sym); continue
        recs = [json.loads(first)] + [json.loads(l) for l in fh if l.strip()]
    df = pd.DataFrame(recs)
    df["date"] = pd.to_datetime(df["ts"].str[:10])
    df["sym"] = sym
    rows.append(df[["date", "sym", "o", "h", "l", "c", "v"]])
panel = pd.concat(rows, ignore_index=True)
for c in "ohlcv":
    panel[c] = panel[c].astype("float64")
panel = panel.drop_duplicates(["date", "sym"]).sort_values(["sym", "date"])
panel.to_parquet("data/daily.parquet", index=False)
print(panel.shape, panel.date.min(), panel.date.max(), panel.sym.nunique())
print(panel.groupby("sym").date.min().sort_values().tail(15))
