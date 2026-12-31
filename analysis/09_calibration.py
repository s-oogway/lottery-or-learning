"""EXPLORATORY: is the theta forecast calibrated? Forecast 'new best in second half' from the first half only."""
from common import *; import json
o={}
for n in ("evotrace","autoresearch"):
    t=pd.read_csv(ROOT/f"results/{n}_runs.csv")
    if n=="evotrace": t=t[t.backend!="shinkaevolve"]
    t["bin"]=pd.cut(t.forecast,[0,.4,.6,.8,.95,1]); g=t.groupby("bin",observed=True).agg(runs=("win2","size"),forecast=("forecast","mean"),actual=("win2","mean"))
    print(n,"mean forecast %.2f actual %.2f"%(t.forecast.mean(),t.win2.mean())); print(g.round(2).to_string()); o[n]=dict(mean_forecast=t.forecast.mean(),actual=t.win2.mean(),bins=[dict(bin=str(i),**r) for i,r in g.iterrows()])
json.dump(o,open(ROOT/"results/calibration.json","w"),indent=1,default=float)
