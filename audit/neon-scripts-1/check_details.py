"""Verify: (1) dry-spell non-independence with bottom ties (no top ties), (2) README simulation table at high precision, (3) exact checks of remaining README numbers."""
import itertools
import math
import pathlib
import sys
import numpy as np

REPO = pathlib.Path("/private/tmp/claude-501/s/616614095551/scratchpad/audit/repo")
sys.path.insert(0, str(REPO / "src"))
from lottery_or_learning import lottery_test, drift_test, record_flags

print("=== 1. Counterexample to README line 40 '(the last two assume no ties at the top)' ===")
xs = [0, 0, 0, 0, 1, 2]  # Unique maximum (no ties at the top!)
by_dry = {}
for p in itertools.permutations(xs):
    f = record_flags(p)
    # split at n=3 (doubling budget 3 -> 6)
    last_rec_idx = max(i for i in range(3) if f[i])
    dry = 2 - last_rec_idx
    win2 = bool(max(p[3:]) > max(p[:3]))
    by_dry.setdefault(dry, []).append(win2)
print(f"xs = {xs} (max is unique, no ties at top), split n=3:")
print(f"  Overall P(new best in second half) = {np.mean([v for vs in by_dry.values() for v in vs]):.6f} (exact 0.5)")
for d in sorted(by_dry):
    print(f"  dry_spell={d}: count={len(by_dry[d]):3d}, P(new best in 2nd half | dry={d}) = {np.mean(by_dry[d]):.6f}")

print("\n=== 2. Re-simulate README lines 47-52 table with 2,000 repeats (exact drift_test, not 1000-MC) ===")
rng = np.random.default_rng(2026)
def sim(kind, N=100):
    x = [0.0]
    for _ in range(N):
        step = rng.normal()
        if kind == "lottery":
            x.append(rng.lognormal())
        elif kind == "random parent":
            x.append(x[rng.integers(len(x))] + step)
        elif kind == "last parent":
            x.append(x[-1] + step)
        elif kind == "best parent":
            x.append(max(x) + step)
    return np.array(x[1:])

# Use exact DP drift_test on 2000 repeats of 20 runs x 100 draws!
# Wait: 2000*20 = 40,000 runs. For lottery_test on continuous N=100 (no ties),
# p_more < 0.05 iff records >= 9! Let's verify critical value for N=100 distinct!
pmf100 = lottery_test(np.arange(100.0))
from lottery_or_learning import poisson_binomial_pmf
pmf_d100 = poisson_binomial_pmf(1.0 / np.arange(1, 101))
for k in range(6, 12):
    print(f"  N=100 distinct: P(R >= {k}) = {pmf_d100[k:].sum():.6f}")
crit = next(k for k in range(1, 101) if pmf_d100[k:].sum() < 0.05)
print(f"  Critical records for N=100 distinct at alpha=0.05: >= {crit} (exact size = {pmf_d100[crit:].sum():.6f})")

REPS = 2000
for kind in ("lottery", "random parent", "last parent", "best parent"):
    lot_rej = 0
    lot_tot = 0
    drift_rej = 0
    for _ in range(REPS):
        runs = [sim(kind, 100) for _ in range(20)]
        for x in runs:
            r = int(record_flags(x).sum())
            if r >= crit:
                lot_rej += 1
            lot_tot += 1
        if drift_test(runs).p < 0.05:
            drift_rej += 1
    print(f"  {kind:16s} | lottery_reject={lot_rej/lot_tot:.4f} ({100*lot_rej/lot_tot:.1f}%) | drift_reject={drift_rej/REPS:.4f} ({100*drift_rej/REPS:.1f}%)")

print("\n=== 3. Check 11_drift_null.py double-rounding ===")
import json
dn = json.load(open(REPO / "results/drift_null.json"))
for k in ("lottery", "random parent", "last parent", "best parent"):
    v = dn["synthetic"][k]
    print(f"  {k:16s}: drift_null.json lottery={v['lottery_reject']:.6f} (round 2 dec: {v['lottery_reject']*100:.0f}%), drift={v['drift_reject']:.6f} (round 2 dec: {v['drift_reject']*100:.0f}%)")
