"""README figure. Left: real logs. Right: causal test. Intervals are 95% bootstraps over runs."""
from common import *; import json, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
INK,INK2,GRID,BLUE,ORANGE="#191919","#666666","#e7e7e7","#257de0","#f47230"
rng=np.random.default_rng(0)
def ci(t):
    a,b=t.records.values,t.expected.values; i=rng.integers(0,len(a),(10000,len(a))); return a.sum()/b.sum(),*np.percentile(a[i].sum(1)/b[i].sum(1),[2.5,97.5]),len(a)
E=pd.read_csv(ROOT/"results/evotrace_runs.csv"); F=pd.read_csv(ROOT/"results/frugalevo_shinka_runs.csv"); A=pd.read_csv(ROOT/"results/autoresearch_runs.csv"); g=lambda b:E[E.backend==b]
rows=[("Autoresearch logs on GitHub",A,BLUE),("GEPA (EvoTrace)",g("gepa"),BLUE),("ShinkaEvolve, working (FrugalEvo)",F,BLUE),("OpenEvolve (EvoTrace)",g("openevolve"),BLUE),("EvoX (EvoTrace)",g("evox"),BLUE),("ShinkaEvolve, bridge bug (EvoTrace)",g("shinkaevolve"),ORANGE)]
C=json.load(open(ROOT/"results/causal.json"))
plt.rcParams.update({"font.family":"Helvetica Neue","font.size":10,"text.color":INK,"axes.edgecolor":GRID,"xtick.color":INK2,"ytick.color":INK})
fig,(p,q)=plt.subplots(1,2,figsize=(11.5,3.9),gridspec_kw=dict(width_ratios=[1.75,1],wspace=.3),facecolor="white")
out={}
for i,(n,t,c) in enumerate(rows[::-1]):
    m,l,h,k=ci(t); out[n]=dict(ratio=m,lo=l,hi=h,runs=k); p.plot([l,h],[i,i],color=c,lw=2,solid_capstyle="round"); p.plot(m,i,"o",ms=9,color=c,mec="white",mew=1.5); p.text(h+.07,i,f"{m:.2f}",va="center",color=INK)
p.set_yticks(range(len(rows)),[f"{n}, {len(t)} runs" for n,t,_ in rows[::-1]]); p.set_xlim(.5,4); p.set_ylim(-.6,len(rows)-.4); p.axvline(1,color=INK2,lw=1,ls=(0,(4,3)),zorder=0); p.text(1.03,len(rows)-.5,"pure lottery = 1",color=INK2,va="bottom",fontsize=9)
p.set_xlabel("New bests, relative to what a lottery would give",color=INK2); p.set_title("Real search logs",loc="left",fontweight="bold",pad=20,fontsize=11)
for i,(a,n,c) in enumerate([("asis","As shipped",ORANGE),("patched","With correct.json\nwritten",BLUE)]):
    r=np.array(C[a]["ratios"]); j=np.linspace(-.16,.16,len(r)); q.plot(i+rng.permutation(j),r,"o",ms=7,color=c,mec="white",mew=1,alpha=.9); q.plot([i-.28,i+.28],[r.mean()]*2,color=INK,lw=2); q.text(i+.31,r.mean(),f"{r.mean():.2f}",va="center")
q.set_xticks([0,1],["As shipped","With correct.json\nwritten"]); q.set_xlim(-.5,1.6); q.set_ylim(0,None); q.axhline(1,color=INK2,lw=1,ls=(0,(4,3)),zorder=0); q.set_ylabel("New bests, relative to a lottery",color=INK2)
q.set_title(f"Same ShinkaEvolve, one file added (toy task, {C['pairs']} seeds)",loc="left",fontweight="bold",pad=20,fontsize=11)
for a in (p,q): a.spines[["top","right","left"]].set_visible(False); a.tick_params(length=0)
p.grid(axis="x",color=GRID,lw=.8); q.grid(axis="y",color=GRID,lw=.8); p.set_axisbelow(True); q.set_axisbelow(True)
fig.savefig(ROOT/"results/figure.png",dpi=180,bbox_inches="tight"); json.dump(out,open(ROOT/"results/figure_values.json","w"),indent=1); print(json.dumps(out,indent=1))
