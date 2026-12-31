"""EXPLORATORY, added after independent review. Second null: direction-neutral drift.
Children that inherit a random parent's score plus symmetric noise reject the lottery with no selection at all.
Under that null (and under the lottery) flipping the sign of every score changes nothing, so per run
bests - worsts is symmetric about 0: exact sign-flip test across runs. Failures are dropped (floor scores).
Ties at the bottom would remove worsts for free, so `adj` repeats it after subtracting each side's tie-exact lottery expectation."""
import json; from common import *
rng=np.random.default_rng(0)
def bw(x):
    a,b=lottery_test(x),lottery_test(-x); return a.records,b.records,a.expected,b.expected
def flip(d,n=20000):
    d=np.asarray(d,float); s=rng.choice([-1,1],(n,len(d))); return float((np.sum((s*d).sum(1)>=d.sum()-1e-9)+1)/(n+1))
def summ(runs):
    q=np.array([bw(x) for x in runs]); d=q[:,0]-q[:,1]; a=(q[:,0]-q[:,2])-(q[:,1]-q[:,3])
    return dict(runs=len(q),ratio_best=q[:,0].sum()/q[:,2].sum(),ratio_worst=q[:,1].sum()/q[:,3].sum(),mean_diff=d.mean(),p=flip(d),mean_adj=a.mean(),p_adj=flip(a),lottery_reject=float(np.mean([lottery_test(x).p_more<.05 for x in runs])))
def sim(kind,N=100):
    x=[0.]
    for i in range(N):
        step=rng.normal() if "skew" not in kind else rng.normal()-rng.exponential(1.0)
        if kind=="lottery": x.append(rng.lognormal())
        elif kind.startswith("random parent"): x.append(x[rng.integers(len(x))]+step)
        elif kind=="last parent": x.append(x[-1]+step)
        else: x.append(max(x)+step)
    return np.array(x[1:])
out={"synthetic":{},"real":{}}
print("SYNTHETIC: false alarms of the sign-flip test at p<.05, 300 repeats of 20 runs x 100 draws")
for k in ("lottery","random parent","random parent, harmful skew","last parent","best parent","best parent, harmful skew"):
    ps=[];lr=[];rb=[]
    for _ in range(300):
        X=[sim(k) for _ in range(20)]; q=np.array([bw(x) for x in X]); ps.append(flip(q[:,0]-q[:,1],1000)); lr+=[lottery_test(x).p_more<.05 for x in X]; rb.append(q[:,0].sum()/q[:,2].sum())
    out["synthetic"][k]=dict(drift_reject=float(np.mean(np.array(ps)<.05)),lottery_reject=float(np.mean(lr)),ratio=float(np.mean(rb))); print(f"  {k:30s}",{a:round(b,3) for a,b in out['synthetic'][k].items()})
json.dump(out,open(ROOT/"results/drift_null.json","w"),indent=1)
kw=dict(float_precision="round_trip"); R={}
d=pd.read_csv(ROOT/"data/evotrace_scores.csv",**kw); d=d[(d.migrant==0)&(d.seed==0)&d.score.notna()]
for (b,r),g in d.groupby(["backend","run"]):
    x=g.score.to_numpy(float); x=x[x>(0 if not (x<0).any() else -1e8)]
    if usable(x): R[b,r]=x
for b in sorted({k[0] for k in R}): out["real"]["EvoTrace "+b]=summ([x for k,x in R.items() if k[0]==b])
out["real"]["EvoTrace, 3 working backends"]=summ([x for k,x in R.items() if "shinka" not in k[0]])
def grp(f,c,lo):
    g={k:v[c].to_numpy(float) for k,v in pd.read_csv(ROOT/f,**kw).groupby("log")}; return {k:x[x>lo] for k,x in g.items() if usable(x[x>lo])}
F=pd.read_csv(ROOT/"data/frugalevo_shinka_scores.csv",**kw); F=F[F.correct.astype(str)=="True"]; F["score"]=pd.to_numeric(F.score,errors="coerce"); F=F[np.isfinite(F.score)]
out["real"]["FrugalEvo ShinkaEvolve (working)"]=summ([x for x in (g.score.to_numpy(float) for _,g in F.groupby("log")) if usable(x)])
A=grp("data/autoresearch_scores.csv","neg_val_bpb",-1e8); out["real"]["autoresearch"]=summ(list(A.values()))
print("REAL"); [print(f"  {k:34s}",{a:(round(b,4) if isinstance(b,float) else b) for a,b in v.items()}) for k,v in out["real"].items()]
D=json.load(open(ROOT/"data/causal_runs.json")); out["causal"]={}
for a in ("asis","patched"):
    X=[np.array(q["scores"]) for q in D if q["arm"]==a]; t=drift_test(X)
    out["causal"][a]=dict(ratio_best=t.bests/sum(lottery_test(x).expected for x in X),ratio_worst=t.worsts/sum(lottery_test(-x).expected for x in X),p=t.p)
json.dump(out,open(ROOT/"results/drift_null.json","w"),indent=1,default=float)
