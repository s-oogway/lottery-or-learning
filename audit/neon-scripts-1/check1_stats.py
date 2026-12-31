"""Independent audit of statistical tests in core.py and analysis scripts."""
import itertools
import math
import sys
import pathlib
import numpy as np
import pandas as pd

REPO = pathlib.Path("/private/tmp/claude-501/s/616614095551/scratchpad/audit/repo")
sys.path.insert(0, str(REPO / "src"))
from lottery_or_learning import core

print("=== 1. Brute-force verification of lottery_test, record_probs, p_second_part_wins ===")
test_cases = [
    [1, 2, 3, 4, 5, 6],
    [1, 1, 2, 2, 3, 3],
    [0, 0, 0, 0, 5, 7],
    [0, 0, 0, 0, 0, 1],
    [1, 2, 2, 2, 2, 2],
    [2, 2, 2, 2, 2],
    [-math.inf, -math.inf, 0.0, 1.0, 1.0, 2.0],
    [-10, -10, -10, -5, -1, 0, 0],
]
for xs in test_cases:
    perms = list(itertools.permutations(xs))
    rec_counts = []
    for p in perms:
        r = 0
        m = -math.inf
        for i, v in enumerate(p):
            if i == 0 or v > m:
                r += 1
                m = v
        rec_counts.append(r)
    emp_pmf = np.bincount(rec_counts, minlength=len(xs) + 1) / len(perms)
    # Independent derivation of record_probs
    vals, counts = np.unique(xs, return_counts=True)
    probs = [counts[j] / counts[j:].sum() for j in range(len(vals))]
    pmf = np.array([1.0])
    for q in probs:
        pmf = np.convolve(pmf, [1 - q, q])
    pmf_padded = np.pad(pmf, (0, len(emp_pmf) - len(pmf)))
    max_diff = np.max(np.abs(emp_pmf - pmf_padded))
    # Compare with core.py
    core_pmf = core.poisson_binomial_pmf(core.record_probs(xs))
    core_diff = np.max(np.abs(pmf - core_pmf))
    # Check p_second_part_wins
    max_w_diff = 0.0
    for n in range(1, len(xs)):
        emp_w = np.mean([max(p[n:]) > max(p[:n]) for p in perms])
        core_w = core.p_second_part_wins(xs, n)
        max_w_diff = max(max_w_diff, abs(emp_w - core_w))
    print(f"  xs={xs}: max_pmf_diff={max_diff:.2e}, core_diff={core_diff:.2e}, max_win2_diff={max_w_diff:.2e}")

print("\n=== 2. Edge cases in core.py ===")
for label, fn in [
    ("empty lottery_test", lambda: core.lottery_test([])),
    ("single element lottery_test", lambda: core.lottery_test([5.0])),
    ("all -inf lottery_test", lambda: core.lottery_test([-math.inf, -math.inf, -math.inf])),
    ("empty drift_test", lambda: core.drift_test([])),
    ("all-equal drift_test", lambda: core.drift_test([[1, 1, 1, 1], [2, 2, 2, 2]])),
    ("with -inf in drift_test", lambda: core.drift_test([[-math.inf, 1, 2, 3], [-math.inf, 1, 2, 3]])),
    ("p_second_part_wins n=0", lambda: core.p_second_part_wins([1, 2, 3], 0)),
    ("fit_theta single elem", lambda: core.fit_theta([True])),
]:
    try:
        res = fn()
        print(f"  {label}: {res}")
    except Exception as e:
        print(f"  {label}: EXCEPTION {type(e).__name__}: {e}")

print("\n=== 3. CRITICAL CHECK: Does drift_test maintain Type I error under ties / bounded / skewed lotteries and drift? ===")
rng = np.random.default_rng(42)

def sim_size(name, gen_run, n_runs=20, reps=2000):
    rejects_raw = 0
    rejects_adj = 0
    mean_b = 0.0
    mean_w = 0.0
    mean_eb = 0.0
    mean_ew = 0.0
    for _ in range(reps):
        runs = [gen_run() for _ in range(n_runs)]
        res = core.drift_test(runs)
        if res.p < 0.05:
            rejects_raw += 1
        # tie-adjusted sign-flip (exact or 1000 MC)
        adj = []
        for x in runs:
            rb = core.lottery_test(x)
            rw = core.lottery_test(-x)
            mean_b += rb.records
            mean_w += rw.records
            mean_eb += rb.expected
            mean_ew += rw.expected
            adj.append((rb.records - rb.expected) - (rw.records - rw.expected))
        adj = np.array(adj)
        # Monte Carlo sign flip for adj
        s = rng.choice([-1, 1], (500, n_runs))
        p_adj = (np.sum((s * adj).sum(1) >= adj.sum() - 1e-12) + 1) / 501
        if p_adj < 0.05:
            rejects_adj += 1
    denom = reps * n_runs
    print(f"  {name:42s} | raw_reject={rejects_raw/reps:.3f} | adj_reject={rejects_adj/reps:.3f} | "
          f"E[b]={mean_b/denom:.2f} (exp {mean_eb/denom:.2f}) | E[w]={mean_w/denom:.2f} (exp {mean_ew/denom:.2f})")

# Pure i.i.d. lotteries
sim_size("i.i.d. Normal (N=100)", lambda: rng.normal(size=100), reps=1000)
sim_size("i.i.d. Lognormal (N=100)", lambda: rng.lognormal(size=100), reps=1000)
sim_size("i.i.d. Poisson(2) (discrete, N=100)", lambda: rng.poisson(2, size=100).astype(float), reps=1000)
sim_size("i.i.d. Geometric(0.5) (discrete, N=100)", lambda: rng.geometric(0.5, size=100).astype(float), reps=1000)
sim_size("i.i.d. max(0, Normal) (floor ties, N=100)", lambda: np.maximum(0.0, rng.normal(size=100)), reps=1000)
sim_size("i.i.d. 10% floor ties + Unif(0,1) (N=100)", lambda: np.where(rng.random(100) < 0.1, 0.0, rng.random(100)), reps=1000)
sim_size("i.i.d. rounded Lognormal (1 dec, N=100)", lambda: np.round(rng.lognormal(size=100), 1), reps=1000)

# Undirected drift (random parent) under realistic geometries
def rand_parent_sym(N=100):
    x = [0.0]
    for _ in range(N):
        x.append(x[rng.integers(len(x))] + rng.normal())
    return np.array(x[1:])

def rand_parent_convex(N=100):
    # Random parent in R^5, minimizing loss near 0 or convex f(x) = ||x||^2 starting at 0
    pts = [np.zeros(5)]
    sc = []
    for _ in range(N):
        p = pts[rng.integers(len(pts))] + rng.normal(0, 0.2, 5)
        pts.append(p)
        sc.append(float(np.sum(p**2)))
    return np.array(sc)

def rand_parent_concave(N=100):
    # Same as causal_run.py: f(x) = 10 - ||x - 1||^2 starting at 0
    pts = [np.zeros(10)]
    sc = []
    for _ in range(N):
        p = pts[rng.integers(len(pts))] + rng.normal(0, 0.15, 10)
        pts.append(p)
        sc.append(float(10.0 - np.sum((p - 1.0)**2)))
    return np.array(sc)

def rand_parent_reflected_floor(N=100):
    # Undirected random walk reflected at 0, starting at 0.5 (e.g. non-negative score starting low)
    x = [0.5]
    for _ in range(N):
        x.append(abs(x[rng.integers(len(x))] + rng.normal(0, 0.5)))
    return np.array(x[1:])

def hill_climb_second_half(N=100):
    # True hill climber on 10D sphere starting at 0, inspect second half [50:]
    x = np.zeros(10)
    b = 10.0 - np.sum((x - 1.0)**2)
    sc = []
    for _ in range(N):
        y = x + rng.normal(0, 0.15, 10)
        v = 10.0 - np.sum((y - 1.0)**2)
        sc.append(v)
        if v > b:
            x, b = y, v
    return np.array(sc[N//2:])

def hill_climb_second_half_noisy_mut(N=100):
    # Hill climber with mixture of small local edits and occasional large broken edits
    x = np.zeros(10)
    b = 10.0 - np.sum((x - 1.0)**2)
    sc = []
    for _ in range(N):
        sigma = 0.15 if rng.random() < 0.8 else 0.6
        y = x + rng.normal(0, sigma, 10)
        v = 10.0 - np.sum((y - 1.0)**2)
        sc.append(v)
        if v > b:
            x, b = y, v
    return np.array(sc[N//2:])

sim_size("random parent, sym N(0,1)", rand_parent_sym, reps=500)
sim_size("random parent, convex f(x)=||x||^2", rand_parent_convex, reps=500)
sim_size("random parent, concave (causal_run obj)", rand_parent_concave, reps=500)
sim_size("random parent, reflected at 0 (start 0.5)", rand_parent_reflected_floor, reps=500)
sim_size("TRUE hill-climb 2nd half (10D sphere)", hill_climb_second_half, reps=500)
sim_size("TRUE hill-climb 2nd half (20% big mut)", hill_climb_second_half_noisy_mut, reps=500)
