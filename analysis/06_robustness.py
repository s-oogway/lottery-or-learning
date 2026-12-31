"""EXPLORATORY checks, chosen after seeing D1/D2."""
import json; from common import *
rng=np.random.default_rng(0); out={}
d=pd.read_csv(ROOT/"data/evotrace_scores.csv",float_precision="round_trip"); d["key"]=d.backend+"/"+d.run
q=d[(d.migrant==0)&d.score.notna()&(d.seed==0)]
E={k:g.score.to_numpy(float) for k,g in q.groupby("key") if usable(g.score.to_numpy(float))}
a=pd.read_csv(ROOT/"data/autoresearch_scores.csv",float_precision="round_trip"); A={k:g.neg_val_bpb.to_numpy(float) for k,g in a.groupby("log")}
def theta_ci(runs):
    """pooled theta (MLE) with cluster bootstrap over runs. Ties make this conservative (theta<1 possible under the lottery)."""
    F=[record_flags(x) for x in runs.values()]; g=np.linspace(-3,4,701); t=np.exp(g)
    L=np.array([sum(np.where(f[1:][:,None],np.log(t/(t+np.arange(1,len(f))[:,None])),np.log(np.arange(1,len(f))[:,None]/(t+np.arange(1,len(f))[:,None]))).sum(0) for _ in [0]) for f in F])
    b=[t[L[rng.integers(0,len(L),len(L))].sum(0).argmax()] for _ in range(2000)]
    return float(t[L.sum(0).argmax()]),float(np.percentile(b,2.5)),float(np.percentile(b,97.5))
def line(name,runs):
    r=[lottery_test(x) for x in runs.values()]; s=pooled([z.records for z in r],[record_probs(x) for x in runs.values()]); w=[x[len(x)//2:].max()>x[:len(x)//2].max() for x in runs.values()]
    h=[lottery_test(x[len(x)//2:]) for x in runs.values()]
    o=dict(runs=len(runs),reject=float(np.mean([z.p_more<.05 for z in r])),ratio=s["ratio"],second_half_ratio=sum(z.records for z in h)/sum(z.expected for z in h),win2=float(np.mean(w)),lottery_win2=float(np.mean([p_second_part_wins(x,len(x)//2) for x in runs.values()])),theta=theta_ci(runs)); out[name]=o
    print(f"{name:44s} runs={o['runs']:3d} reject={o['reject']:.2f} ratio={o['ratio']:.2f} 2nd-half={o['second_half_ratio']:.2f} win2={o['win2']:.2f} (lottery {o['lottery_win2']:.2f}) theta={o['theta'][0]:.2f} [{o['theta'][1]:.2f},{o['theta'][2]:.2f}]")
line("D1 all",E); line("D1 working backends (no Shinka)",{k:v for k,v in E.items() if not k.startswith("shinka")})
for b in ("shinkaevolve","evox","openevolve_native","gepa_native"): line("D1 "+b,{k:v for k,v in E.items() if k.startswith(b)})
W={k:v for k,v in E.items() if not k.startswith("shinka")}
line("D1 working, ALE",{k:v for k,v in W.items() if "ahc" in k}); line("D1 working, math",{k:v for k,v in W.items() if "ahc" not in k})
line("D2 all",A)
C={k:x for k,x in A.items() if record_flags(x).sum()/len(x)<=1/3 and "tree.tsv" not in k}
line("D2 minus logs with >1/3 records",C)
own=lambda k:k.split("/")[0]
R=[]
for _ in range(500):
    pick={}; ks=list(C); rng.shuffle(ks)
    for k in ks: pick.setdefault(own(k),k)
    r=[lottery_test(C[k]) for k in pick.values()]; R.append((np.mean([z.p_more<.05 for z in r]),sum(z.records for z in r)/sum(z.expected for z in r)))
R=np.array(R); print(f"D2 one random log per owner ({len(pick)} owners): reject {R[:,0].mean():.2f}, ratio {R[:,1].mean():.2f}"); out["D2 one per owner"]=dict(owners=len(pick),reject=R[:,0].mean(),ratio=R[:,1].mean())
# how strong must learning be for one run to be detectable?
for N in (50,100,200):
    crit=next(k for k in range(1,N) if poisson_binomial_pmf(1/np.arange(1,N+1))[k:].sum()<.05)
    th=next(t for t in np.arange(1,12,.05) if poisson_binomial_pmf(t/(t+np.arange(N)))[crit:].sum()>=.8); out[f"mde N={N}"]=dict(records_needed=crit,theta80=float(th)); print(f"N={N}: need >= {crit} records; 80% power needs theta >= {th:.2f}")
# is Shinka different from the other backends on the SAME problems with the same model?
prob=lambda k:d[d.key==k].problem.iloc[0]; mod=lambda k:d[d.key==k].model.iloc[0]
ra={k:lottery_test(x).ratio for k,x in E.items() if mod(k)=="deepseek-reasoner"}
D=[]
for k in ra:
    if k.startswith("shinka"):
        o=[v for j,v in ra.items() if not j.startswith("shinka") and prob(j)==prob(k)]
        if o: D.append(np.mean(o)-ra[k])
D=np.array(D); sg=np.array([np.mean(D*rng.choice([-1,1],len(D))) for _ in range(20000)]); p=float(np.mean(np.abs(sg)>=abs(D.mean())))
print(f"same problem+model: other backends' ratio minus Shinka = {D.mean():.2f} over {len(D)} runs, sign-flip p={p:.4f}"); out["paired_vs_shinka"]=dict(diff=float(D.mean()),n=len(D),p=p)
json.dump(out,open(ROOT/"results/robustness.json","w"),indent=1)
