import urllib.parse
import csv, json, os, time, urllib.request, urllib.error
import pandas as pd
os.makedirs("data/smid/yh", exist_ok=True)
syms = []
for f, tag in (("ind_niftymidcap150list", "MID"), ("ind_niftysmallcap250list", "SMALL")):
    for r in csv.DictReader(open(f"data/smid/{f}.csv", encoding="utf-8-sig")):
        syms.append((r["Symbol"].strip(), tag))
bad = []
for i, (s, tag) in enumerate(syms):
    f = f"data/smid/yh/{s}.json"
    if os.path.exists(f):
        continue
    url = f"https://query1.finance.yahoo.com/v8/finance/chart/{urllib.parse.quote(s)}.NS?period1=1472688000&period2=1796400000&interval=1d"
    for a in range(3):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
            open(f, "wb").write(urllib.request.urlopen(req, timeout=40).read()); break
        except urllib.error.HTTPError as e:
            if e.code == 404: bad.append(s); break
            time.sleep(3 * (a + 1))
        except Exception:
            time.sleep(3)
    time.sleep(0.25)
json.dump({"syms": syms, "bad": bad}, open("data/smid/meta.json", "w"))
print("done", len(syms), "bad", len(bad))
