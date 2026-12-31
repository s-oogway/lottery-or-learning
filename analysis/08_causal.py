"""Causal test: does the missing correct.json alone turn ShinkaEvolve into a lottery? usage: 08_causal.py <dir with run outputs>"""
import glob,json,sys; from common import *
if len(sys.argv)>1: json.dump([json.load(open(f)) for f in sorted(glob.glob(sys.argv[1]+"/*/run.json"))],open(ROOT/"data/causal_runs.json","w"))
D=json.load(open(ROOT/"data/causal_runs.json")); by={(d["arm"],d["seed"]):d for d in D}; seeds=sorted({s for a,s in by if ("asis",s) in by and ("patched",s) in by})
out={"pairs":len(seeds)}; rng=np.random.default_rng(0)
for a in ("asis","patched"):
    X=[np.array(by[a,s]["scores"]) for s in seeds]; r=[lottery_test(x) for x in X]; b=pooled([z.records for z in r],[record_probs(x) for x in X])
    out[a]=dict(ratio=b["ratio"],p_more=b["p_more"],reject=int(sum(z.p_more<.05 for z in r)),median_best=float(np.median([x.max() for x in X])),programs=sum(by[a,s]["n"] for s in seeds),marked_correct=sum(by[a,s]["correct"] for s in seeds),random_parents=sum(by[a,s]["random_parent_msgs"] for s in seeds),ratios=[z.ratio for z in r],best=[float(x.max()) for x in X])
for k in ("ratios","best"):
    d=np.array(out["patched"][k])-np.array(out["asis"][k]); null=(rng.choice([-1,1],(100000,len(d)))*d).mean(1)
    out["diff_"+k]=dict(mean=float(d.mean()),wins=int((d>0).sum()),p=float((np.sum(np.abs(null)>=abs(d.mean())-1e-12)+1)/100001))
json.dump(out,open(ROOT/"results/causal.json","w"),indent=1); print(json.dumps({k:({a:b for a,b in v.items() if a not in("ratios","best")} if isinstance(v,dict) else v) for k,v in out.items()},indent=1))
