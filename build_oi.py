import pandas as pd, glob
import paths
cols=['DATE','INSTRUMENT','SYMBOL','EXPIRY','STRIKE','OPTION_TYPE','CLOSE','OPEN_INT','CHG_IN_OI']
out=[]
for f in sorted(glob.glob(f"{paths.TRADE}/fo_20*.csv")):
    for ch in pd.read_csv(f,usecols=cols,chunksize=1_000_000):
        ch=ch[ch.SYMBOL.isin(['NIFTY','BANKNIFTY'])&ch.INSTRUMENT.isin(['FUTIDX','OPTIDX'])]
        out.append(ch)
    print(f,flush=True)
D=pd.concat(out); D['DATE']=pd.to_datetime(D.DATE); D['EXPIRY']=pd.to_datetime(D.EXPIRY)
rows=[]
for (sym,d),g in D.groupby(['SYMBOL','DATE']):
    fut=g[g.INSTRUMENT=='FUTIDX'].sort_values('EXPIRY'); op=g[g.INSTRUMENT=='OPTIDX']
    if fut.empty or op.empty: continue
    ne=op.EXPIRY.min()
    c,p=op[op.OPTION_TYPE=='CE'],op[op.OPTION_TYPE=='PE']
    cn,pn=c[c.EXPIRY==ne],p[p.EXPIRY==ne]
    rows.append(dict(sym=sym,date=d,fut_oi=fut.OPEN_INT.sum(),fut_doi=fut.CHG_IN_OI.sum(),fut_close=fut.CLOSE.iloc[0],
        pcr_all=p.OPEN_INT.sum()/max(c.OPEN_INT.sum(),1),pcr_near=pn.OPEN_INT.sum()/max(cn.OPEN_INT.sum(),1),
        call_oi=c.OPEN_INT.sum(),put_oi=p.OPEN_INT.sum()))
pd.DataFrame(rows).to_parquet('data/oi_daily.parquet'); print(len(rows))
