# Post-hoc (not pre-registered) "investor view" of the locked OOS results. Reads results only; does not re-run the model.
import pandas as pd, numpy as np
r=pd.read_csv("results/oos/monthly_returns.csv",index_col=0,parse_dates=True).loc["2017":"2025"]
cpi=pd.read_csv("data/raw/CPIAUCSL_latest.csv",index_col=0,parse_dates=True).iloc[:,0]
inf=cpi.loc["2016-12-01":"2025-12-01"]; infl=inf.iloc[-1]/inf.iloc[0]
print("inflation factor",infl)
ER={"SPY":.000945,"IEF":.0015,"GLD":.0040}
cols=["a_static","b_kmeans","c_hmm","d_emergency","e_trend","bench_6040","bench_spy"]
for c in cols:
    x=r[c]; nav=(1+x).cumprod()*10000
    dd=nav/nav.cummax()-1
    # longest underwater months
    uw=(dd<0).astype(int); run=m=0
    for v in uw: run=run+1 if v else 0; m=max(m,run)
    r12=(1+x).rolling(12).apply(np.prod)-1
    print(f"{c:12s} end ${nav.iloc[-1]:,.0f} real ${nav.iloc[-1]/infl:,.0f} worstM {x.min():.1%} worst12 {r12.min():.1%} posM {(x>0).mean():.0%} uw_max {m}m ddDate {dd.idxmin().date()}")
# expense drag
for v in ["a_static","b_kmeans","d_emergency","e_trend"]:
    s=pd.read_csv(f"results/oos/signals_{v}.csv",index_col=0,parse_dates=True).loc["2017":"2025"]
    w=s[["SPY","IEF","GLD","CASH"]].mean()
    drag=sum(w[k]*ER[k] for k in ER)
    print(v,"avg w",w.round(2).to_dict(),"ER drag %.3f%%"%(drag*100))
s=pd.read_csv("results/oos/signals_b_kmeans.csv",index_col=0,parse_dates=True).loc["2017":"2025"]
print(s[["SPY","IEF","GLD","CASH"]].resample("YE").mean().round(2))
print("regimes",s.regime.value_counts().to_dict())
# rolling 3y win rate vs 6040 and static
b=r.b_kmeans
for o in ["bench_6040","a_static","bench_spy"]:
    w36=((1+b).rolling(36).apply(np.prod) > (1+r[o]).rolling(36).apply(np.prod)).iloc[35:].mean()
    yr=(r.resample("YE").apply(lambda z:(1+z).prod()-1))
    print("vs",o,"36m win",round(w36,2),"years won",(yr.b_kmeans>yr[o]).sum(),"/9")
# without 2024-25
x=r.loc["2017":"2023"]
print(((1+x).prod()**(12/len(x))-1).round(3))
