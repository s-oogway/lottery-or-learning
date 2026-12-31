import sys,pathlib; ROOT=pathlib.Path(__file__).parents[1]; sys.path.insert(0,str(ROOT/"src"))
import numpy as np, pandas as pd
from lottery_or_learning import *
def usable(x): return len(x)>=20 and len(np.unique(x))>=5
def pooled(obs,ps):
    """two one-sided exact p-values for a sum of independent Bernoullis"""
    pmf=poisson_binomial_pmf(np.concatenate([np.atleast_1d(p) for p in ps])); o=int(np.sum(obs))
    return dict(obs=o,expected=float(sum(np.sum(p) for p in ps)),ratio=o/float(sum(np.sum(p) for p in ps)),p_more=float(min(1,pmf[o:].sum())),p_fewer=float(min(1,pmf[:o+1].sum())))
def analyse(runs):
    """runs: dict name -> score array (draws only). Returns per-run frame + pooled summary of H1-H5."""
    rows=[]
    for k,x in runs.items():
        N=len(x); n=N//2; r=lottery_test(x); f=record_flags(x); a,b=lottery_test(x[:n]),lottery_test(x[n:])
        th=fit_theta(f[:n]); d=n-1-np.flatnonzero(f[:n])[-1]
        rows.append(dict(run=k,N=N,records=r.records,expected=r.expected,ratio=r.ratio,p_more=r.p_more,p_fewer=r.p_fewer,win2=bool(x[n:].max()>x[:n].max()),
          p_win2=p_second_part_wins(x,n),rec1=a.records,exp1=a.expected,rec2=b.records,exp2=b.expected,p2_more=b.p_more,p2_fewer=b.p_fewer,theta1=th,forecast=p_new_best(n,N-n,th),coin=p_new_best(n,N-n),dry=d/n,theta=fit_theta(f)))
    t=pd.DataFrame(rows); X=list(runs.values()); s={}
    k=int((t.p_more<.05).sum()); s["H1_runs"]=len(t); s["H1_reject"]=k; s["H1_reject_frac"]=k/len(t)
    s["H1_reject_too_few"]=int((t.p_fewer<.05).sum())
    s["H1_pooled"]=pooled(t.records,[record_probs(x) for x in X])
    s["H2_coinflip"]=pooled(t.win2,[t.p_win2.values])
    s["H3_first_half"]=pooled(t.rec1,[record_probs(x[:len(x)//2]) for x in X]); s["H3_second_half"]=pooled(t.rec2,[record_probs(x[len(x)//2:]) for x in X])
    s["H3_second_half_reject"]=int((t.p2_more<.05).sum())
    rng=np.random.default_rng(0); L=t.dry>=t.dry.median(); w=t.win2.values.astype(float)
    diff=w[L].mean()-w[~L].mean(); null=[(lambda q:w[q].mean()-w[~q].mean())(rng.permutation(L.values)) for _ in range(10000)]
    s["H4"]=dict(long=float(w[L].mean()),short=float(w[~L].mean()),diff=float(diff),p=float(np.mean(np.abs(null)>=abs(diff)-1e-12)))
    ll=lambda p:-(w*np.log(p)+(1-w)*np.log(1-p)); g=ll(t.coin.values)-ll(t.forecast.values)
    bs=[rng.choice(g,len(g)).mean() for _ in range(10000)]
    s["H5"]=dict(coin=float(ll(t.coin.values).mean()),theta=float(ll(t.forecast.values).mean()),gain=float(g.mean()),ci=[float(q) for q in np.percentile(bs,[2.5,97.5])])
    return t,s
def show(s):
    for k,v in s.items(): print(f"  {k:22s}", {a:(round(b,4) if isinstance(b,float) else b) for a,b in v.items()} if isinstance(v,dict) else (round(v,3) if isinstance(v,float) else v))
