"""Deep check of drift_test tie handling:
1. Compare Method A (split_records), Method B (mean-centered strict records), Method C (single random tie-break)
   on skewed tied i.i.d. distributions (including ones with >= 5 distinct values) AND rounded monotone-transformed random walks.
2. Check real datasets (EvoTrace, Autoresearch, FrugalEvo) under all 3 methods to see if any real-data conclusion depends on tie handling.
3. Check why README table has 4% for random parent / last parent (exact discrete size).
"""
import itertools
import math
import pathlib
import sys
import numpy as np
import pandas as pd

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "repo/src"))
import lottery_or_learning.core as core

rng = np.random.default_rng(123)

def rand_tiebreak_diff(x, rng):
    # Break ties once per run with independent U(0,1); negate both (x, u) for -x
    u = rng.random(len(x))
    # strict upper records of (x, u)
    bx, bu = -math.inf, -1.0
    b = 0
    for xv, uv in zip(x, u):
        if xv > bx or (xv == bx and uv > bu):
            b += 1
            bx, bu = xv, uv
    # strict lower records of (x, u) = upper records of (-x, -u)
    wx, wu = math.inf, 2.0
    w = 0
    for xv, uv in zip(x, u):
        if xv < wx or (xv == wx and uv < wu):
            w += 1
            wx, wu = xv, uv
    return float(b - w)

def centered_diff(x):
    b = float(core.record_flags(x).sum()) - float(core.record_probs(x).sum())
    w = float(core.record_flags(-x).sum()) - float(core.record_probs(-x).sum())
    return b - w

def split_diff(x):
    return core.split_records(x) - core.split_records(-x)

def signflip_reject_rate(ds_mat, alpha=0.05, mc=4000):
    reps, k = ds_mat.shape
    rej = 0
    if k <= 12:
        signs = np.array(list(itertools.product((1, -1), repeat=k)), dtype=float)
        # vectorized in batches
        for i in range(reps):
            row = ds_mat[i]
            p = np.mean(signs @ row >= row.sum() - 1e-9)
            if p < alpha:
                rej += 1
    else:
        for i in range(reps):
            row = ds_mat[i]
            signs = rng.choice([-1.0, 1.0], size=(mc, k))
            p = (np.sum(signs @ row >= row.sum() - 1e-9) + 1) / (mc + 1)
            if p < alpha:
                rej += 1
    return rej / reps

def gen_rounded_exp_rw(N=100, step=0.2, decimals=1):
    # Symmetric random walk W_t, then monotone transform exp(W_t), then rounded!
    # Without rounding, exp(W_t) has identical records to W_t (strictly symmetric).
    # With rounding, floor ties occur more at low values than high values!
    w = np.cumsum(rng.normal(0, step, N))
    return np.round(np.exp(w), decimals)

def gen_rounded_exp_tree(N=100, step=0.3, decimals=1):
    w = [0.0]
    for _ in range(N):
        w.append(w[rng.integers(len(w))] + rng.normal(0, step))
    return np.round(np.exp(np.array(w[1:])), decimals)

def gen_heavy_floor_usable(p_zero, N=100):
    # Reject until >= 5 distinct values (passes usable())
    while True:
        x = np.where(rng.random(N) < p_zero, 0.0, rng.random(N))
        if len(np.unique(x)) >= 5:
            return x

def gen_discrete_heavy_floor(p_zero, N=100):
    # 90% zeros, 10% discrete {1, 2, 3, 4} -> passes usable() when all 5 occur
    while True:
        x = np.where(rng.random(N) < p_zero, 0.0, rng.integers(1, 5, N).astype(float))
        if len(np.unique(x)) >= 5:
            return x

print("=== 1. Comparing tie methods on extreme & realistic tied nulls (alpha=0.05, reps=1000) ===")
cases = [
    ("iid 90% zero + U(0,1) [usable]", lambda: gen_heavy_floor_usable(0.90, 100)),
    ("iid 94% zero + U(0,1) [usable]", lambda: gen_heavy_floor_usable(0.94, 100)),
    ("iid 90% zero + {1..4} [usable]", lambda: gen_discrete_heavy_floor(0.90, 100)),
    ("iid 95% zero + {1..4} [N=100]", lambda: np.where(rng.random(100) < 0.95, 0.0, rng.integers(1, 5, 100).astype(float))),
    ("iid 95% zero + U(0,1) [N=50]", lambda: np.where(rng.random(50) < 0.95, 0.0, rng.random(50))),
    ("iid Bernoulli(0.05) [N=100]", lambda: (rng.random(100) < 0.05).astype(float)),
    ("iid Poisson(0.3) [N=100]", lambda: rng.poisson(0.3, 100).astype(float)),
    ("iid Poisson(2) [N=100]", lambda: rng.poisson(2, 100).astype(float)),
    ("iid max(0, Normal) [N=100]", lambda: np.maximum(0.0, rng.normal(size=100))),
    ("rounded exp(RW), 1 dec [N=100]", lambda: gen_rounded_exp_rw(100, 0.3, 1)),
    ("rounded exp(RW), 0 dec [N=100]", lambda: gen_rounded_exp_rw(100, 0.3, 0)),
    ("rounded exp(tree), 0 dec [N=100]", lambda: gen_rounded_exp_tree(100, 0.5, 0)),
]

reps = 800
for name, gen in cases:
    for k in (10, 20):
        # Generate reps*k runs
        xs = [gen() for _ in range(reps * k)]
        mA = np.array([split_diff(x) for x in xs]).reshape(reps, k)
        mB = np.array([centered_diff(x) for x in xs]).reshape(reps, k)
        mC = np.array([rand_tiebreak_diff(x, rng) for x in xs]).reshape(reps, k)
        rA = signflip_reject_rate(mA)
        rB = signflip_reject_rate(mB)
        rC = signflip_reject_rate(mC)
        print(f"  {name:34s} k={k:2d} | split={rA:.3f}  centered={rB:.3f}  randTB={rC:.3f} | E[A]={mA.mean():+.3f} skewA={((mA-mA.mean())**3).mean()/(mA.std()**3+1e-12):+.2f}")

print("\n=== 2. Real datasets under all 3 tie methods ===")
DATA = ROOT / "repo/data"
et = pd.read_csv(DATA / "evotrace_scores.csv", float_precision="round_trip")
et = et[(et["migrant"] == 0) & (et["seed"] == 0) & et["score"].notna()]
et_runs = {}
for (b, r), g in et.groupby(["backend", "run"]):
    x = g["score"].to_numpy(float)
    xf = x[x > (0 if not (x < 0).any() else -1e8)]
    if len(xf) >= 20 and len(np.unique(xf)) >= 5:
        et_runs[(b, r, "ALE" if g["problem"].iloc[0].startswith("ahc") else "math")] = xf

ar = pd.read_csv(DATA / "autoresearch_scores.csv", float_precision="round_trip")
ar_all = {}
for k, g in ar.groupby("log"):
    x = g["neg_val_bpb"].to_numpy(float)
    xf = x[x > -1e8]
    if len(xf) >= 20 and len(np.unique(xf)) >= 5:
        ar_all[k] = xf
def shift(x):
    a = np.maximum.accumulate(x)[:-1]
    b = np.minimum.accumulate(x[::-1])[::-1][1:]
    return bool((b > a)[2:-2].any())
ar_clean = {k: x for k, x in ar_all.items() if not (core.record_flags(x).sum()/len(x) > 1/3 or "tree.tsv" in k) and not shift(x)}

fg = pd.read_csv(DATA / "frugalevo_shinka_scores.csv", float_precision="round_trip")
fg = fg[fg["correct"].astype(str) == "True"].copy()
fg["score"] = pd.to_numeric(fg["score"], errors="coerce")
fg = fg[np.isfinite(fg["score"])]
fg_runs = [g["score"].to_numpy(float) for _, g in fg.groupby("log") if len(g) >= 20 and len(np.unique(g["score"])) >= 5]

datasets = [
    ("Autoresearch clean (51)", list(ar_clean.values())),
    ("EvoTrace gepa_native (28)", [x for k, x in et_runs.items() if k[0] == "gepa_native"]),
    ("EvoTrace openevolve (39)", [x for k, x in et_runs.items() if k[0] == "openevolve_native"]),
    ("EvoTrace evox (26)", [x for k, x in et_runs.items() if k[0] == "evox"]),
    ("EvoTrace shinkaevolve (17)", [x for k, x in et_runs.items() if k[0] == "shinkaevolve"]),
    ("EvoTrace 3w math 2nd half (47)", [x[len(x)//2:] for k, x in et_runs.items() if "shinka" not in k[0] and k[2] == "math" and len(x[len(x)//2:])>=20 and len(np.unique(x[len(x)//2:]))>=5]),
    ("EvoTrace 3w ALE 2nd half (40)", [x[len(x)//2:] for k, x in et_runs.items() if "shinka" not in k[0] and k[2] == "ALE" and len(x[len(x)//2:])>=20 and len(np.unique(x[len(x)//2:]))>=5]),
    ("FrugalEvo Shinka (46)", fg_runs),
]
for name, xs in datasets:
    p_split = core.drift_test(xs, draws=100_000, seed=0).p
    d_cent = np.array([centered_diff(x) for x in xs])
    signs = np.random.default_rng(0).choice([-1.0, 1.0], (100_000, len(d_cent)))
    p_cent = (np.sum(signs @ d_cent >= d_cent.sum() - 1e-9) + 1) / 100_001
    # Random tie-breaking: median and 90% interval of p across 50 random tie-break realizations
    p_rtbs = []
    for s in range(50):
        r2 = np.random.default_rng(s + 100)
        d_rtb = np.array([rand_tiebreak_diff(x, r2) for x in xs])
        sg = np.random.default_rng(s + 200).choice([-1.0, 1.0], (20_000, len(d_rtb)))
        p_rtbs.append((np.sum(sg @ d_rtb >= d_rtb.sum() - 1e-9) + 1) / 20_001)
    # Also report tie fraction
    tie_fracs = [1.0 - len(np.unique(x)) / len(x) for x in xs]
    print(f"  {name:32s} | med_tie={np.median(tie_fracs):.2f} max_tie={np.max(tie_fracs):.2f} | p_split={p_split:.5g}  p_cent={p_cent:.5g}  p_rtb_med={np.median(p_rtbs):.5g} [{np.quantile(p_rtbs,0.1):.4g}, {np.quantile(p_rtbs,0.9):.4g}]")
