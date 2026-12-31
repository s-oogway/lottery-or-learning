"""EXPLORATORY: do the results survive (a) dropping the early part of each run, (b) dropping logs with a clean level shift? Failures dropped throughout."""
import json; from common import *
kw=dict(float_precision="round_trip"); G={}
d=pd.read_csv(ROOT/"data/evotrace_scores.csv",**kw); d=d[(d.migrant==0)&(d.seed==0)&d.score.notna()]
for (b,r),g in d.groupby(["backend","run"]): x=g.score.to_numpy(float); G.setdefault("EvoTrace "+b,[]).append(x[x>(0 if not (x<0).any() else -1e8)])
G["EvoTrace, 3 working backends"]=sum((v for k,v in G.items() if "shinka" not in k),[])
G["autoresearch"]=[x[x>-1e8] for x in (g.neg_val_bpb.to_numpy(float) for _,g in pd.read_csv(ROOT/"data/autoresearch_scores.csv",**kw).groupby("log"))]
def shift(x): # some point k (at least 3 scores on each side) after which every score beats every earlier one
    a,b=np.maximum.accumulate(x)[:-1],np.minimum.accumulate(x[::-1])[::-1][1:]; return bool((b>a)[2:-2].any())
def s(X):
    X=[x for x in X if usable(x)]; r=[lottery_test(x) for x in X]; t=drift_test(X); return dict(runs=len(X),lottery_reject=int(sum(z.p_more<.05 for z in r)),ratio=sum(z.records for z in r)/sum(z.expected for z in r),bests=t.bests,worsts=t.worsts,drift_p=t.p)
o={}
for k,X in G.items():
    for n,Y in {"all":X,"drop first 25%":[x[len(x)//4:] for x in X],"drop first 50%":[x[len(x)//2:] for x in X],"drop level-shift logs":[x for x in X if not shift(x)]}.items():
        o[k+" | "+n]=s(Y); print(f"{k:30s} {n:22s}",{a:(round(b,4) if isinstance(b,float) else b) for a,b in o[k+' | '+n].items()})
json.dump(o,open(ROOT/"results/stress.json","w"),indent=1)
