import pandas as pd, requests, os, time
d=pd.read_parquet('data/daily.parquet').query("sym=='NIFTY-50'").date
days=[x for x in sorted(d) if x>=pd.Timestamp('2021-01-01')]
s=requests.Session(); s.headers['User-Agent']='Mozilla/5.0'
bad=[]
for x in days:
    f=f"data/part/{x:%Y-%m-%d}.csv"
    if os.path.exists(f) and os.path.getsize(f)>300: continue
    for a in range(3):
        try:
            r=s.get(f"https://nsearchives.nseindia.com/content/nsccl/fao_participant_oi_{x:%d%m%Y}.csv",timeout=30)
            if r.status_code==200: open(f,'wb').write(r.content);break
            if r.status_code==404: bad.append(str(x.date()));break
        except Exception: time.sleep(2)
        time.sleep(1)
    time.sleep(0.15)
print('days',len(days),'missing',len(bad),bad[:10])
