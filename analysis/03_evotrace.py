import json; from common import *
d=pd.read_csv(ROOT/"data/evotrace_scores.csv",float_precision="round_trip"); d["key"]=d.backend+"/"+d.run
def get(d,seed=False,drop_fail=False):
    q=d[(d.migrant==0)&d.score.notna()]
    if not seed: q=q[q.seed==0]
    else: q=pd.concat([q[q.seed==1].groupby("key",sort=False).head(1),q[q.seed==0]])
    out={}
    for k,g in q.groupby("key",sort=True):
        x=g.score.to_numpy(float)
        if drop_fail: x=x[x>(0 if not (x<0).any() else -1e8)]
        if usable(x): out[k]=x
    return out
t,s=analyse(get(d)); info=d.drop_duplicates("key").set_index("key")[["backend","problem","model"]]
t=t.join(info,on="run"); t["domain"]=np.where(t.problem.str.startswith("ahc"),"ALE","math"); t.to_csv(ROOT/"results/evotrace_runs.csv",index=False)
print("PRIMARY"); show(s); res={"primary":s}
for name,kw in [("incl. seed",dict(seed=True)),("drop failures",dict(drop_fail=True))]:
    _,s=analyse(get(d,**kw)); print(name); show(s); res[name]=s
for col in ("backend","domain","model"):
    for v,g in t.groupby(col):
        r=get(d); r={k:r[k] for k in g.run}
        if len(r)>=5:
            _,s=analyse(r); res[f"{col}={v}"]=s
            print(f"{col}={v:18s} runs={len(r):3d} reject={s['H1_reject_frac']:.2f} ratio={s['H1_pooled']['ratio']:.2f} | 2nd-half win {s['H2_coinflip']['obs']}/{len(r)} exp {s['H2_coinflip']['expected']:.1f} | within-2nd-half ratio {s['H3_second_half']['ratio']:.2f} (p_more={s['H3_second_half']['p_more']:.3f})")
json.dump(res,open(ROOT/"results/evotrace_summary.json","w"),indent=1)
