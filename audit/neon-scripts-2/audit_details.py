"""Audit CLI behavior, EvoTrace math/ALE tie sensitivity, and causal_run.py fairness details."""
import json
import math
import pathlib
import subprocess
import sys
import tempfile
import numpy as np
import pandas as pd

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "repo/src"))
import lottery_or_learning.core as core

print("=== 1. EvoTrace 3 working math 2nd half: strict vs split_records vs centered ===")
et = pd.read_csv(ROOT / "repo/data/evotrace_scores.csv", float_precision="round_trip")
et = et[(et["migrant"] == 0) & (et["seed"] == 0) & et["score"].notna()]
math_2h = []
ale_2h = []
evox_all = []
for (b, r), g in et.groupby(["backend", "run"]):
    x = g["score"].to_numpy(float)
    xf = x[x > (0 if not (x < 0).any() else -1e8)]
    if b == "evox" and len(xf) >= 20 and len(np.unique(xf)) >= 5:
        evox_all.append((r, xf))
    if "shinka" in b:
        continue
    h = xf[len(xf)//2:]
    if len(h) >= 20 and len(np.unique(h)) >= 5:
        if g["problem"].iloc[0].startswith("ahc"):
            ale_2h.append((b + "/" + r, h))
        else:
            math_2h.append((b + "/" + r, h))

for label, items in [("math 2nd half", math_2h), ("ALE 2nd half", ale_2h), ("EvoX all", evox_all)]:
    xs = [x for _, x in items]
    rng = np.random.default_rng(0)
    d_raw = np.array([int(core.record_flags(x).sum()) - int(core.record_flags(-x).sum()) for x in xs], float)
    d_split = np.array([core.split_records(x) - core.split_records(-x) for x in xs], float)
    d_cent = np.array([(core.record_flags(x).sum() - core.record_probs(x).sum()) - (core.record_flags(-x).sum() - core.record_probs(-x).sum()) for x in xs], float)
    signs = rng.choice([-1.0, 1.0], (100_000, len(xs)))
    p_raw = (np.sum(signs @ d_raw >= d_raw.sum() - 1e-9) + 1) / 100_001
    p_split = (np.sum(signs @ d_split >= d_split.sum() - 1e-9) + 1) / 100_001
    p_cent = (np.sum(signs @ d_cent >= d_cent.sum() - 1e-9) + 1) / 100_001
    print(f"  {label:16s} (k={len(xs)}): raw sum={d_raw.sum():+.1f} p={p_raw:.5g} | split sum={d_split.sum():+.2f} p={p_split:.5g} | cent sum={d_cent.sum():+.2f} p={p_cent:.5g}")
    # Top 3 largest diffs between split and raw
    diffs = sorted([(abs(ds - dr), nm, dr, ds, len(x), len(np.unique(x))) for (nm, x), dr, ds in zip(items, d_raw, d_split)], reverse=True)
    for _, nm, dr, ds, n, u in diffs[:3]:
        print(f"      top tie shift: {nm[:52]:52s} N={n:2d} uniq={u:2d} raw={dr:+.1f} split={ds:+.2f}")

print("\n=== 2. Check CLI on edge cases ===")
env = {"PYTHONPATH": str(ROOT / "repo/src")}
with tempfile.TemporaryDirectory() as td:
    td = pathlib.Path(td)
    # 2a. Tied Poisson(2) lottery across 10 runs
    rng = np.random.default_rng(7)
    files = []
    for i in range(10):
        f = td / f"run{i}.csv"
        vals = rng.poisson(2, 81)
        f.write_text("score\n" + "\n".join(map(str, vals)) + "\n")
        files.append(str(f))
    r = subprocess.run([sys.executable, "-m", "lottery_or_learning", *files, "--column", "score"],
                       capture_output=True, text=True, env=env)
    print("CLI on 10 Poisson(2) runs (last 5 lines):")
    for line in r.stdout.strip().splitlines()[-5:]:
        print("  " + line)

    # 2b. Single run with ALL fails -> skipped -> no usable logs
    f_bad = td / "bad.tsv"
    f_bad.write_text("val_bpb\n1.0\n0\n0\n0\n0\n0\n")
    r2 = subprocess.run([sys.executable, "-m", "lottery_or_learning", str(f_bad), "--column", "val_bpb", "--minimize", "--fail-at-or-below", "0"],
                        capture_output=True, text=True, env=env)
    print(f"CLI all-fail exit={r2.returncode}, stdout={r2.stdout.strip()!r}, stderr={r2.stderr.strip()!r}")

    # 2c. Single run with 5 identical scores (still >= 5 ok!) -> check CLI behavior!
    f_const = td / "const.tsv"
    f_const.write_text("val_bpb\n1.0\n1.0\n1.0\n1.0\n1.0\n1.0\n")
    r3 = subprocess.run([sys.executable, "-m", "lottery_or_learning", str(f_const), "--column", "val_bpb", "--minimize"],
                        capture_output=True, text=True, env=env)
    print(f"CLI constant exit={r3.returncode}:\n  " + "\n  ".join(r3.stdout.strip().splitlines()))

    # 2d. Single run with all fails in x[0] only (fail at baseline) and 5 valid scores
    f_fail0 = td / "fail0.tsv"
    f_fail0.write_text("s\n0\n0\n1\n2\n3\n4\n5\n")
    r4 = subprocess.run([sys.executable, "-m", "lottery_or_learning", str(f_fail0), "--column", "s", "--fail-at-or-below", "0"],
                        capture_output=True, text=True, env=env)
    print(f"CLI fail-at-row1 (dropped as baseline + row2 fail) exit={r4.returncode}:\n  " + "\n  ".join(r4.stdout.strip().splitlines()))

print("\n=== 3. Check causal_run.py details ===")
# Verify causal_runs.json structure, lengths, and exact stats
cd = json.load(open(ROOT / "repo/data/causal_runs.json"))
print(f"Total entries in causal_runs.json: {len(cd)}")
lens = set((r["arm"], r["n"], len(r["scores"])) for r in cd)
print(f"Distinct (arm, n, len(scores)): {lens}")
seeds_a = sorted(r["seed"] for r in cd if r["arm"] == "asis")
seeds_p = sorted(r["seed"] for r in cd if r["arm"] == "patched")
print(f"Seeds asis: {seeds_a}")
print(f"Seeds patched: {seeds_p}")
# Check if any score in causal_runs.json is > 10 (impossible since 10 - sum >= ... wait <= 10!)
max_sc = max(max(r["scores"]) for r in cd)
min_sc = min(min(r["scores"]) for r in cd)
print(f"Score range across all causal runs: [{min_sc:.4f}, {max_sc:.4f}]")
# Check how causal_run.py handles initial program (gen 0): [0.0]*10 has score 10 - 10*(1)^2 = 0.0!
print("Initial program score for [0.0]*10:", 10.0 - sum((0.0 - 1.0)**2 for _ in range(10)))
# Check first scores of each seed in both arms
first_a = [r["scores"][0] for r in cd if r["arm"] == "asis"]
first_p = [r["scores"][0] for r in cd if r["arm"] == "patched"]
print(f"Mean 1st score: asis={np.mean(first_a):.4f}, patched={np.mean(first_p):.4f}")
# Check if the stub mutator uses the SAME seed across both arms
print(f"Seed 0 first 3 scores: asis={[round(x,4) for x in cd[0]['scores'][:3]]}, patched={[round(x,4) for x in [r for r in cd if r['arm']=='patched' and r['seed']==cd[0]['seed']][0]['scores'][:3]]}")
