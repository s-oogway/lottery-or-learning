"""EXPLORATORY, added after an independent review; corrected after the Gemini Neon audit (ties).
Second null: aimless drift. Children that inherit a random parent's score plus symmetric noise beat the lottery test
with no selection at all. If going up and going down are equally likely, bests and worsts are too: sign-flip test across runs.
Failures are dropped (floor scores)."""
import json; from common import *
rng=np.random.default_rng(0)
def summ(runs):
    b=[lottery_test(x) for x in runs]; w=[lottery_test(-x) for x in runs]; t=drift_test(runs)
    return dict(runs=len(runs),bests=t.bests,worsts=t.worsts,ratio_best=t.bests/sum(z.expected for z in b),ratio_worst=t.worsts/sum(z.expected for z in w),excess=t.excess,p=t.p,lottery_reject=int(sum(z.p_more<.05 for z in b)))
def tree(step,x0=0.,f=lambda z:z):
    x=[x0]
    for _ in range(100): x.append(f(x[rng.integers(len(x))]+step()))
    return np.array(x[1:])
def chain(best,skew=0.):
    x=[0.]
    for _ in range(100): x.append((max(x) if best else x[-1])+rng.normal()-(rng.exponential(skew) if skew else 0))
    return np.array(x[1:])
SIM={"independent draws":lambda:rng.lognormal(size=100),"independent draws, many ties":lambda:rng.poisson(2,100).astype(float),"random parent":lambda:tree(rng.normal),"random parent, harmful changes":lambda:tree(lambda:rng.normal()-rng.exponential()),
 "last parent":lambda:chain(False),"best parent":lambda:chain(True),"best parent, harmful changes":lambda:chain(True,1.),"KNOWN FAILURE: random parent, starts at a hard floor":lambda:tree(lambda:rng.normal(0,.5),.5,abs)}
out={"synthetic":{},"real":{},"causal":{}}; print("SYNTHETIC, 1000 repeats of 20 runs x 100 draws: share rejecting at .05")
for k,g in SIM.items():
    dr=[];lr=[]
    for _ in range(1000):
        X=[g() for _ in range(20)]; dr.append(drift_test(X,draws=2000,seed=int(rng.integers(1<<31))).p<.05); lr+=[lottery_test(x).p_more<.05 for x in X]
    out["synthetic"][k]=dict(lottery_reject=float(np.mean(lr)),drift_reject=float(np.mean(dr))); print(f"  {k:52s} lottery test {np.mean(lr):.3f}  drift test {np.mean(dr):.3f}")
kw=dict(float_precision="round_trip"); R={}
d=pd.read_csv(ROOT/"data/evotrace_scores.csv",**kw); d=d[(d.migrant==0)&(d.seed==0)&d.score.notna()]
for (b,r),g in d.groupby(["backend","run"]):
    x=g.score.to_numpy(float); x=x[x>(0 if not (x<0).any() else -1e8)]
    if usable(x): R[b,r]=x
for b in sorted({k[0] for k in R}): out["real"]["EvoTrace "+b]=summ([x for k,x in R.items() if k[0]==b])
out["real"]["EvoTrace, 3 working backends"]=summ([x for k,x in R.items() if "shinka" not in k[0]])
F=pd.read_csv(ROOT/"data/frugalevo_shinka_scores.csv",**kw); F=F[F.correct.astype(str)=="True"]; F["score"]=pd.to_numeric(F.score,errors="coerce"); F=F[np.isfinite(F.score)]
out["real"]["FrugalEvo ShinkaEvolve (working)"]=summ([x for x in (g.score.to_numpy(float) for _,g in F.groupby("log")) if usable(x)])
A=pd.read_csv(ROOT/"data/autoresearch_scores.csv",**kw); A=[x[x>-1e8] for x in (g.neg_val_bpb.to_numpy(float) for _,g in A.groupby("log"))]; out["real"]["autoresearch"]=summ([x for x in A if usable(x)])
D=json.load(open(ROOT/"data/causal_runs.json"))
for a in ("asis","patched"): out["causal"][a]=summ([np.array(q["scores"]) for q in D if q["arm"]==a])
print("REAL and CONTROLLED"); [print(f"  {k:34s}",{a:(round(b,5) if isinstance(b,float) else b) for a,b in v.items()}) for g in ("real","causal") for k,v in out[g].items()]
json.dump(out,open(ROOT/"results/drift_null.json","w"),indent=1)
