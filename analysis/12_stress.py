"""EXPLORATORY: do the results survive dropping the early part, splitting by task type, dropping doubtful logs, and one vote per owner? Failures dropped.
The math/ALE split was suggested by the Gemini Neon audit after an earlier version wrongly pooled the two."""
import json; from common import *
kw=dict(float_precision="round_trip"); G={}
d=pd.read_csv(ROOT/"data/evotrace_scores.csv",**kw); d=d[(d.migrant==0)&(d.seed==0)&d.score.notna()]
for (b,r),g in d.groupby(["backend","run"]):
    x=g.score.to_numpy(float); x=x[x>(0 if not (x<0).any() else -1e8)]; t="ALE" if g.problem.iloc[0].startswith("ahc") else "math"
    for k in ([f"EvoTrace {b}"] + ([] if "shinka" in b else ["EvoTrace 3 working","EvoTrace 3 working, "+t])): G.setdefault(k,[]).append(x)
def shift(x): # some point, at least 3 scores from either end, after which every score beats every earlier one
    a,b=np.maximum.accumulate(x)[:-1],np.minimum.accumulate(x[::-1])[::-1][1:]; return bool((b>a)[2:-2].any())
A={k:g.neg_val_bpb.to_numpy(float) for k,g in pd.read_csv(ROOT/"data/autoresearch_scores.csv",**kw).groupby("log")}; A={k:x[x>-1e8] for k,x in A.items()}; A={k:x for k,x in A.items() if usable(x)}
kept_only=lambda k,x:record_flags(x).sum()/len(x)>1/3 or "tree.tsv" in k
C={k:x for k,x in A.items() if not kept_only(k,x) and not shift(x)}
G["autoresearch"]=list(A.values()); G["autoresearch, clean"]=list(C.values())
def s(X):
    X=[x for x in X if usable(x)]; r=[lottery_test(x) for x in X]; t=drift_test(X); return dict(runs=len(X),median_len=float(np.median([len(x) for x in X])),lottery_reject=int(sum(z.p_more<.05 for z in r)),ratio=sum(z.records for z in r)/sum(z.expected for z in r),bests=t.bests,worsts=t.worsts,ratio_worst=t.worsts/sum(lottery_test(-x).expected for x in X),p=t.p)
o={}
for k,X in G.items():
    for n,f in (("all",0),("drop first 25%",.25),("second half",.5)):
        o[k+" | "+n]=s([x[int(len(x)*f):] for x in X]); print(f"{k:30s} {n:15s}",{a:(round(b,5) if isinstance(b,float) else b) for a,b in o[k+' | '+n].items()})
def owners(runs):
    q={}
    for k,x in runs.items():
        if usable(x): q.setdefault(k.split("/")[0],[]).append(split_records(x)-split_records(-x))
    d=np.array([np.mean(v) for v in q.values()]); z=np.random.default_rng(0).choice([-1,1],(100000,len(d))); return dict(owners=len(d),p=float((np.sum(z@d>=d.sum()-1e-9)+1)/100001))
o["autoresearch counts"]=dict(logs=len(A),owners=len({k.split("/")[0] for k in A}),kept_only=sum(kept_only(k,x) for k,x in A.items()),level_shift=sum(shift(x) for x in A.values()),clean=len(C))
o["autoresearch, clean, one vote per owner"]=dict(all=owners(C),second_half=owners({k:x[len(x)//2:] for k,x in C.items()}))
for k in list(o)[-2:]: print(k,o[k])
json.dump(o,open(ROOT/"results/stress.json","w"),indent=1,default=int)
