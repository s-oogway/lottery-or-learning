"""Kill-test: size under several lotteries, power against searchers that use feedback."""
import sys, pathlib, json; sys.path.insert(0, str(pathlib.Path(__file__).parents[1]/"src"))
import numpy as np
from lottery_or_learning import *
rng=np.random.default_rng(1)
f=lambda x:-np.sum((x-.3)**2,-1)
def lot(draw): return lambda N: draw(N)
def climb(D,s):
    def g(N):
        x=rng.uniform(-1,1,D); b=f(x); o=[b]
        for _ in range(N-1):
            y=x+rng.normal(0,s,D); v=f(y); o.append(v)
            if v>b: x,b=y,v
        return np.array(o)
    return g
def climb_fail(D,s,q):
    g=climb(D,s)
    def h(N):
        o=g(N); o[rng.random(N)<q]=-1e9; return o
    return h
def drift(k): return lambda N: rng.normal(0,1,N)+k*np.arange(N)/N
P={"lottery normal":lot(lambda N:rng.normal(size=N)),"lottery cauchy":lot(lambda N:rng.standard_cauchy(N)),
"lottery 40% fails":lot(lambda N:np.where(rng.random(N)<.4,0,rng.random(N))),"lottery 6 levels":lot(lambda N:rng.integers(0,6,N)),
"drift 1sd":drift(1),"drift 2sd":drift(2),"drift 4sd":drift(4),"hill-climb D=5":climb(5,.1),"hill-climb D=20":climb(20,.05),"hill-climb D=5, 40% fails":climb_fail(5,.1,.4)}
out={}
for N in (30,100):
    for k,g in P.items():
        R=[lottery_test(g(N)) for _ in range(1000)]
        out[f"{k}|{N}"]=dict(reject=float(np.mean([r.p_more<.05 for r in R])),ratio=float(np.mean([r.ratio for r in R])))
        print(f"N={N:3d} {k:28s} reject={out[f'{k}|{N}']['reject']:.3f} ratio={out[f'{k}|{N}']['ratio']:.2f}")
json.dump(out,open(pathlib.Path(__file__).parents[1]/"results/power.json","w"),indent=1)
