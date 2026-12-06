import pandas as pd, requests, os, time, io
p = pd.read_parquet('data/daily.parquet'); syms = set(p.sym.unique())
days = [x for x in sorted(p.query("sym=='NIFTY-50'").date) if x >= pd.Timestamp('2021-01-01')]
os.makedirs('data/deliv', exist_ok=True)
s = requests.Session(); s.headers['User-Agent'] = 'Mozilla/5.0'
bad = []
for x in days:
    f = f"data/deliv/{x:%Y-%m-%d}.parquet"
    if os.path.exists(f):
        continue
    for a in range(3):
        try:
            r = s.get(f"https://nsearchives.nseindia.com/products/content/sec_bhavdata_full_{x:%d%m%Y}.csv", timeout=40)
            if r.status_code == 200:
                df = pd.read_csv(io.StringIO(r.text), skipinitialspace=True)
                df.columns = [c.strip() for c in df.columns]
                df = df[df.SERIES.str.strip() == 'EQ']; df = df[df.SYMBOL.isin(syms)].copy()
                for c in ('DELIV_PER', 'DELIV_QTY', 'TTL_TRD_QNTY'):
                    df[c] = pd.to_numeric(df[c], errors='coerce')
                df[['SYMBOL', 'DELIV_PER', 'DELIV_QTY', 'TTL_TRD_QNTY']].to_parquet(f)
                break
            if r.status_code == 404:
                bad.append(str(x.date())); break
        except Exception:
            time.sleep(2)
        time.sleep(1)
    time.sleep(0.15)
print('days', len(days), 'missing', len(bad), bad[:10])
