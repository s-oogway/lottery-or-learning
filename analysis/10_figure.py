"""README figure: new bests and new worsts, each relative to a lottery. Values: results/drift_null.json and results/stress.json (run 11 and 12 first)."""
from common import *; import json, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
INK,INK2,GRID,BLUE,ORANGE="#191919","#666666","#e7e7e7","#257de0","#f47230"
J=json.load(open(ROOT/"results/drift_null.json")); X=json.load(open(ROOT/"results/stress.json"))
R=J["real"]; C=J["causal"]; ps=lambda p:"p < .001" if p<.001 else f"p = {p:.3f}" if p<.1 else f"p = {p:.2f}"
R["clean"]=X["autoresearch, clean | all"]; R["clean"]["ratio_best"]=X["autoresearch, clean | all"]["ratio"]; R["clean"]["ratio_worst"]=X["autoresearch, clean | all"]["ratio_worst"]
g=lambda k:(R[k]["ratio_best"],R[k]["ratio_worst"],R[k]["p"]); c=lambda k:(C[k]["ratio_best"],C[k]["ratio_worst"],C[k]["p"])
rows=[("h","Real runs, no known fault"),("Autoresearch logs on GitHub",51,g("clean")),("GEPA",28,g("EvoTrace gepa_native")),("ShinkaEvolve (FrugalEvo logs)",46,g("FrugalEvo ShinkaEvolve (working)")),("OpenEvolve",39,g("EvoTrace openevolve_native")),("EvoX",26,g("EvoTrace evox")),
 ("h","Real runs, feedback cut by the bridge bug"),("ShinkaEvolve (EvoTrace)",17,g("EvoTrace shinkaevolve")),
 ("h","Our controlled test, toy task and no LLM"),("ShinkaEvolve, bug fixed",20,c("patched")),("ShinkaEvolve, as shipped",20,c("asis"))]
assert [R[k]["runs"] for k in ("clean","EvoTrace gepa_native","FrugalEvo ShinkaEvolve (working)","EvoTrace openevolve_native","EvoTrace evox","EvoTrace shinkaevolve")]==[51,28,46,39,26,17]
plt.rcParams.update({"font.family":["Arial","DejaVu Sans"],"font.size":10,"text.color":INK})
fig,ax=plt.subplots(figsize=(9.2,5.2),facecolor="white"); y=0; ticks=[]
for r in rows:
    if r[0]=="h": y-=.35; ax.text(-.02,y,r[1],transform=ax.get_yaxis_transform(),ha="right",va="center",fontweight="bold"); y-=1; continue
    n,k,(b,w,p)=r; ax.plot([w,b],[y,y],color="#c9c9c9",lw=2,zorder=1); ax.plot(w,y,"s",ms=8.5,color=ORANGE,mec="white",mew=1.5,zorder=3); ax.plot(b,y,"o",ms=10,color=BLUE,mec="white",mew=1.5,zorder=3)
    ax.text(3.45,y,ps(p),va="center",color=INK2); ax.text(-.02,y,f"{n}, {k} runs",transform=ax.get_yaxis_transform(),ha="right",va="center"); y-=1
    if "GitHub" in n: ax.text(b,y+1.38,"new bests",ha="center",va="bottom",color=INK2,fontsize=9.5); ax.text(w,y+1.38,"new worsts",ha="center",va="bottom",color=INK2,fontsize=9.5)
ax.axvline(1,color=INK2,lw=1,ls=(0,(4,3)),zorder=0,ymax=.93); ax.set_xlim(.5,3.4); ax.set_ylim(y+.4,.35); ax.set_yticks([]); ax.set_xticks([1,1.5,2,2.5,3],["1\n(lottery)","1.5","2","2.5","3"])
ax.set_xlabel("How often the run set a new best or new worst, relative to a pure lottery",color=INK2,labelpad=6); ax.tick_params(length=0,colors=INK2); ax.grid(axis="x",color=GRID,lw=.8); ax.set_axisbelow(True); ax.spines[:].set_visible(False)
fig.savefig(ROOT/"results/figure.png",dpi=170,bbox_inches="tight",pad_inches=.2)
