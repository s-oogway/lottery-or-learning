"""Inspect failure filtering, tie structure, and anomalies in evotrace_scores.csv, autoresearch_scores.csv, and frugalevo_shinka_scores.csv."""
import pathlib
import numpy as np
import pandas as pd

ROOT = pathlib.Path(__file__).resolve().parents[1]
DATA = ROOT / "repo/data"

print("=== 1. EvoTrace failure filtering check ===")
et = pd.read_csv(DATA / "evotrace_scores.csv", float_precision="round_trip")
et0 = et[(et["migrant"] == 0) & (et["seed"] == 0) & et["score"].notna()]
neg_runs = []
zero_runs_with_neg = []
for (b, r), g in et0.groupby(["backend", "run"]):
    x = g["score"].to_numpy(float)
    has_neg = (x < 0).any()
    has_zero = (x == 0).any()
    min_v = x.min()
    max_v = x.max()
    if has_neg:
        n_huge_neg = int((x <= -1e8).sum())
        n_small_neg = int(((x < 0) & (x > -1e8)).sum())
        n_zero = int((x == 0).sum())
        n_pos = int((x > 0).sum())
        neg_runs.append((b, r, min_v, max_v, n_huge_neg, n_small_neg, n_zero, n_pos))
print(f"Runs with ANY negative score: {len(neg_runs)}")
for row in neg_runs:
    print(f"  {row[0]:18s} {row[1][:45]:45s} min={row[2]:.3g} max={row[3]:.3g} | <=-1e8:{row[4]} (-1e8,0):{row[5]} ==0:{row[6]} >0:{row[7]}")

# Check runs where ALL non-negative scores have many 0s or tiny values or near-ties
print("\nEvoTrace runs where min > 0 has ties at min or max:")
for (b, r), g in et0.groupby(["backend", "run"]):
    x = g["score"].to_numpy(float)
    xf = x[x > (0 if not (x < 0).any() else -1e8)]
    if len(xf) >= 20:
        min_ties = int((xf == xf.min()).sum())
        max_ties = int((xf == xf.max()).sum())
        if min_ties >= 10 or max_ties >= 10:
            print(f"  {b:18s} {r[:45]:45s} N={len(xf):2d} uniq={len(np.unique(xf)):2d} min_ties={min_ties:2d} (min={xf.min():.4g}) max_ties={max_ties:2d} (max={xf.max():.4g})")

print("\n=== 2. Check EvoTrace ALE vs Math per backend (second half) ===")
for b in ("gepa_native", "openevolve_native", "evox", "shinkaevolve"):
    for dom in ("math", "ALE"):
        xs = []
        for (bb, r), g in et0.groupby(["backend", "run"]):
            if bb != b:
                continue
            d = "ALE" if g["problem"].iloc[0].startswith("ahc") else "math"
            if d != dom:
                continue
            x = g["score"].to_numpy(float)
            xf = x[x > (0 if not (x < 0).any() else -1e8)]
            h = xf[len(xf)//2:]
            if len(h) >= 20 and len(np.unique(h)) >= 5:
                xs.append(h)
        if xs:
            bests = sum(int(np.sum(np.concatenate([[True], x[1:] > np.maximum.accumulate(x)[:-1]]))) for x in xs)
            worsts = sum(int(np.sum(np.concatenate([[True], (-x)[1:] > np.maximum.accumulate(-x)[:-1]]))) for x in xs)
            print(f"  {b:18s} {dom:4s} 2nd half: runs={len(xs):2d}, bests={bests:3d}, worsts={worsts:3d}")

print("\n=== 3. Autoresearch kept_only & level_shift details ===")
ar = pd.read_csv(DATA / "autoresearch_scores.csv", float_precision="round_trip")
for k, g in ar.groupby("log"):
    x = g["neg_val_bpb"].to_numpy(float)
    xf = x[x > -1e8]
    if len(xf) < 20 or len(np.unique(xf)) < 5:
        print(f"  Dropped after removing fails: {k} (raw N={len(x)}, ok N={len(xf)}, uniq={len(np.unique(xf))})")

print("\n=== 4. Check FrugalEvo data details ===")
fg = pd.read_csv(DATA / "frugalevo_shinka_scores.csv", float_precision="round_trip")
print(f"  total rows={len(fg)}, unique logs={fg['log'].nunique()}")
print(f"  correct value counts: {fg['correct'].value_counts(dropna=False).to_dict()}")
