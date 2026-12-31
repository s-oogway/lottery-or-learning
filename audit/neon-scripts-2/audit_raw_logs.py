"""Independent audit of all 18 raw EvoTrace ShinkaEvolve runs + comparison to repo/data/evotrace_scores.csv."""
import csv
import glob
import math
import pathlib
import re
from collections import Counter

import numpy as np
import pandas as pd

ROOT = pathlib.Path(__file__).resolve().parents[1]
RAW = ROOT / "evotrace_shinka_raw"

run_dirs = sorted([p for p in RAW.iterdir() if p.is_dir()])
print(f"Found {len(run_dirs)} raw ShinkaEvolve run directories.")

# Check evaluate.py wrappers
wrappers = set()
correct_json_mentions = 0
print_score_runs = []
for d in run_dirs:
    ev = (d / "evaluate.py").read_text(errors="replace")
    if "correct.json" in ev:
        correct_json_mentions += 1
    idx = ev.find('if __name__ == "__main__":')
    wrappers.add(ev[idx:] if idx != -1 else "NO_MAIN")
    if "print(" in ev:
        # check what is printed
        prints = re.findall(r"print\([^\n]+\)", ev)
        if any("score" in p.lower() or "radii" in p.lower() or "val" in p.lower() for p in prints):
            print_score_runs.append((d.name, prints[:5]))

print(f"Distinct __main__ wrappers across 18 evaluate.py files: {len(wrappers)}")
print(f"Mentions of correct.json across 18 evaluate.py files: {correct_json_mentions}")
for w in wrappers:
    print("Wrapper:\n" + w)
print(f"Evaluators with score-like print statements: {len(print_score_runs)}")
for nm, ps in print_score_runs:
    print(f"  {nm}: {ps}")

# Parse evolution_run.log for all 18 runs
csv_df = pd.read_csv(ROOT / "repo/data/evotrace_scores.csv", float_precision="round_trip")
csv_shinka = csv_df[csv_df["backend"] == "shinkaevolve"]

totals = Counter()
per_run = []
for d in run_dirs:
    log = (d / "evolution_run.log").read_text(errors="replace")
    init_false = len(re.findall(r"Initial program evaluated - correct: False", log))
    init_true = len(re.findall(r"Initial program evaluated - correct: True", log))
    valid_false = len(re.findall(r"has valid results - correct=False", log))
    valid_true = len(re.findall(r"has valid results - correct=True", log))
    any_true = len(re.findall(r"correct[=:] ?True", log))
    rand_inc = len(re.findall(r"No correct programs\. Randomly sampled incorrect program", log))
    fix_mode = len(re.findall(r"FIX MODE: Attempting", log))
    gen_fix = len(re.findall(r"Generated FIX prompt", log))
    new_best = len(re.findall(r"New best program:", log))
    archive_add = len(re.findall(r"added to archive|replaced .* in archive", log))
    migrated = len(re.findall(r"Migrated program", log))
    emb_401 = len(re.findall(r"Error getting embedding: Error code: 401", log))
    # Extract scores from log
    init_scores = re.findall(r"Initial program evaluated - correct: (?:True|False), score: ([^\s,]+)", log)
    ev_scores = re.findall(r"has valid results - correct=(?:True|False), score=([^\s,\n]+)", log)
    nan_scores = sum(1 for s in init_scores + ev_scores if s.lower() == "nan")
    totals["init_false"] += init_false
    totals["init_true"] += init_true
    totals["valid_false"] += valid_false
    totals["valid_true"] += valid_true
    totals["any_true"] += any_true
    totals["rand_inc"] += rand_inc
    totals["fix_mode"] += fix_mode
    totals["gen_fix"] += gen_fix
    totals["new_best"] += new_best
    totals["archive_add"] += archive_add
    totals["migrated"] += migrated
    totals["emb_401"] += emb_401
    totals["nan_scores"] += nan_scores
    # Compare with repo/results/shinka_log_audit.csv
    per_run.append(dict(
        run=d.name, init_false=init_false, valid_false=valid_false, any_true=any_true,
        rand_inc=rand_inc, fix_mode=fix_mode, gen_fix=gen_fix, emb_401=emb_401,
        nan_scores=nan_scores, n_eval_scores=len(ev_scores),
    ))

    # Compare score multiset with evotrace_scores.csv (non-seed, non-migrant)
    # Match folder name to csv run name (note strong_seed__ maps to strong_seed/)
    csv_name = d.name.replace("strong_seed__", "strong_seed/")
    sub = csv_shinka[(csv_shinka["run"] == csv_name) & (csv_shinka["seed"] == 0) & (csv_shinka["migrant"] == 0)]
    log_floats = sorted([float(s) for s in ev_scores if s.lower() != "nan"])
    csv_floats = sorted([float(x) for x in sub["score"].dropna().tolist()])
    if len(log_floats) != len(csv_floats) or (log_floats and max(abs(a - b) for a, b in zip(log_floats, csv_floats)) > 1e-9):
        print(f"SCORE MISMATCH in {d.name}: log={len(log_floats)}, csv={len(csv_floats)}")

print("\nTotals across all 18 raw ShinkaEvolve logs:")
for k, v in totals.items():
    print(f"  {k:18s}: {v}")

# Compare directly with repo/results/shinka_log_audit.csv
audit_csv = pd.read_csv(ROOT / "repo/results/shinka_log_audit.csv")
print(f"\nComparing with repo/results/shinka_log_audit.csv ({len(audit_csv)} rows):")
mismatches = 0
for row in per_run:
    csv_name = row["run"].replace("strong_seed__", "strong_seed/")
    m = audit_csv[audit_csv["run"] == csv_name]
    assert len(m) == 1, f"Missing {csv_name}"
    r = m.iloc[0]
    checks = [
        ("random_incorrect_parent", row["rand_inc"]),
        ("fix_mode", row["fix_mode"]),
        ("evaluated_correct_true", row["any_true"]),
        ("evaluated_correct_false", row["valid_false"]),
        ("embedding_auth_error", row["emb_401"]),
    ]
    for col, val in checks:
        if int(r[col]) != val:
            print(f"  MISMATCH {csv_name} {col}: csv={r[col]} vs raw={val}")
            mismatches += 1
print(f"Audit CSV mismatches: {mismatches}")

# Check distinct non-fail scores per run (why 17 of 18 in figure?)
print("\nPer-run score summary in evotrace_scores.csv (shinkaevolve, seed=0, migrant=0):")
for run, g in csv_shinka[(csv_shinka["seed"] == 0) & (csv_shinka["migrant"] == 0)].groupby("run"):
    x = g["score"].dropna().to_numpy(float)
    xf = x[x > (0 if not (x < 0).any() else -1e8)]
    print(f"  {run:65s} N={len(x):3d} uniq={len(np.unique(x)):3d} | drop_fail N={len(xf):3d} uniq={len(np.unique(xf)):3d}")
