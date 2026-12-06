import numpy as np, pandas as pd, ql, fam_smid as F
import importlib, sys
sys.argv=['x']; src=open('scan_stocks.py').read().replace("\nmain()\n","\n"); exec(src)
U=universe_smid(); idx=U["C"].index; s=pd.Series(idx,index=idx)
rebM=pd.Series(idx.isin(s.groupby([idx.year,idx.month]).max()),index=idx)
tot=(U["C"].ffill().iloc[-1]/U["C"].bfill().iloc[0]).rank(pct=True)
def test(trad,costmult,liq_floor=None):
    V=dict(U); t=trad.copy()
    if liq_floor: t=t&(F.liq>=liq_floor)
    V["trad"]=t; V["cost"]=U["cost"]*costmult
    ew=t.astype(float); ew=ew.div(ew.sum(axis=1).replace(0,np.nan),axis=0)
    bench=run(V,ew.where(rebM,np.nan).ffill().fillna(0))
    out={}
    S=signals(V)
    for n in ("illiquid_amihud","above_200dma","resid_mom126","risk_adj_mom252"):
        pick=(S[n].where(t).rank(axis=1,pct=True)>=0.8).astype(float)
        W=pick.div(pick.sum(axis=1).replace(0,np.nan),axis=0).where(rebM,np.nan).ffill().fillna(0)
        r=run(V,W); a=r-bench
        out[n]=(round(a[IS0:IS1].mean()*252*100,1),round(a[OOS0:].mean()*252*100,1),round(float(a[OOS0:].mean()/a[OOS0:].std()*np.sqrt(len(a[OOS0:]))),2), round(ql.metrics(r[OOS0:])["mdd"]*100))
    return out
t2=U["trad"].copy(); t2.loc[:,tot[tot>0.75].index]=False
print("base            ",test(U["trad"],1))
print("costs x2        ",test(U["trad"],2))
print("drop top25% winners",test(t2,1))
print("drop winners + costs x2",test(t2,2))
print("liquidity >= 10cr/day",test(U["trad"],1,1e8))
