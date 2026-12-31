"""Check: (1) evotrace_scores.csv vs evotrace_shinka_raw logs, (2) ALE 2nd half deterioration, (3) autoresearch owner-clustered drift test, (4) causal_run.py fairness & inspection."""
import json
import pathlib
import re
import sys
import numpy as np
import pandas as pd

AUDIT = pathlib.Path("/private/tmp/claude-501/s/616614095551/scratchpad/audit")
REPO = AUDIT / "repo"
RAW = AUDIT / "evotrace_shinka_raw"
sys.path.insert(0, str(REPO / "src"))
from lottery_or_learning import lottery_test, drift_test, record_flags

# 1. Verify evotrace_scores.csv scores match evolution_run.log scores for all 18 ShinkaEvolve runs!
print("=== 1. Cross-check evotrace_scores.csv against raw evolution_run.log ===")
df = pd.read_csv(REPO / "data/evotrace_scores.csv", float_precision="round_trip")
sh = df[df.backend == "shinkaevolve"]
for run_name, g in sh.groupby("run"):
    raw_dir = RAW / run_name.replace("/", "__")
    log_txt = (raw_dir / "evolution_run.log").read_text(errors="replace")
    # Extract scores from "Program <uuid> added to DB - score: <val>."
    log_scores = [float(m) for m in re.findall(r"Program [0-9a-f-]+ added to DB - score: ([^.\s]+(?:\.\d+)?(?:[eE][+-]?\d+)?)\.", log_txt)]
    # Wait: regex for scientific/float before trailing period:
    log_scores = [float(m) for m in re.findall(r"Program [0-9a-f-]+ added to DB - score: ([-+]?\d*\.?\d+(?:[eE][-+]?\d+)?)\.", log_txt)]
    csv_nonseed = g[g.seed == 0].score.to_numpy(float)
    csv_seed = g[g.seed == 1].score.to_numpy(float)
    # In log_scores, first is gen 0, next 99 are gen 1..99 (in completion order, whereas csv is sorted by iteration_found!)
    match_multiset = np.allclose(sorted(log_scores[1:]), sorted(csv_nonseed), rtol=1e-12, atol=1e-12) if len(log_scores) == 100 and len(csv_nonseed) == 99 else False
    match_order = np.allclose(log_scores[1:], csv_nonseed, rtol=1e-12, atol=1e-12) if len(log_scores) == 100 and len(csv_nonseed) == 99 else False
    # Check if ordering by completion vs iteration_found changes lottery_test!
    if len(log_scores) == 100 and len(csv_nonseed) == 99:
        r_csv = lottery_test(csv_nonseed)
        r_log = lottery_test(log_scores[1:])
        ord_diff = f"csv_rec={r_csv.records} vs log_rec={r_log.records}"
    else:
        ord_diff = f"len_log={len(log_scores)} len_csv={len(csv_nonseed)}"
    print(f"  {run_name[:46]:46s} | seed_rows={len(csv_seed)} nonseed={len(csv_nonseed)} log={len(log_scores)} | set_eq={match_multiset} ord_eq={match_order} | {ord_diff}")

# 2. Check ALE vs Math across FULL run AND 2nd half (both raw and tie-adjusted)
print("\n=== 2. EvoTrace 3 working backends: FULL vs 1st half vs 2nd half, MATH vs ALE ===")
q = df[(df.migrant == 0) & (df.seed == 0) & df.score.notna() & (df.backend != "shinkaevolve")]
def usable(x):
    return len(x) >= 20 and len(np.unique(x)) >= 5

rng = np.random.default_rng(0)
for dom, pred in [("ALL 3 working", lambda p: True), ("MATH", lambda p: not p.startswith("ahc")), ("ALE", lambda p: p.startswith("ahc"))]:
    for part, slicer in [("full", lambda x: x), ("drop25", lambda x: x[len(x)//4:]), ("2nd_half", lambda x: x[len(x)//2:])]:
        runs = []
        for (b, r), g in q.groupby(["backend", "run"]):
            if not pred(g.problem.iloc[0]):
                continue
            x = g.score.to_numpy(float)
            x = x[x > (0 if not (x < 0).any() else -1e8)]
            y = slicer(x)
            if usable(y):
                runs.append(y)
        dt = drift_test(runs)
        rb = dt.bests / sum(lottery_test(y).expected for y in runs)
        rw = dt.worsts / sum(lottery_test(-y).expected for y in runs)
        adj = np.array([(lottery_test(y).records - lottery_test(y).expected) - (lottery_test(-y).records - lottery_test(-y).expected) for y in runs])
        s = rng.choice([-1, 1], (50000, len(adj)))
        p_adj = float((np.sum((s * adj).sum(1) >= adj.sum() - 1e-12) + 1) / 50001)
        print(f"  {dom:14s} | {part:8s}: runs={dt.runs:2d}, b={dt.bests:3d}, w={dt.worsts:3d}, rb={rb:.3f}, rw={rw:.3f}, p={dt.p:.4g}, p_adj={p_adj:.4g}")

# 3. Inspect ALE 2nd half: why worsts > bests? Also check EvoTrace failures/ties in ALE vs Math!
print("\n=== 3. Inspect ALE 2nd half score trends (Spearman/slope) & ties ===")
from scipy.stats import spearmanr
for dom, pred in [("MATH", lambda p: not p.startswith("ahc")), ("ALE", lambda p: p.startswith("ahc"))]:
    rhos = []
    diffs_bw = []
    for (b, r), g in q.groupby(["backend", "run"]):
        if not pred(g.problem.iloc[0]):
            continue
        x = g.score.to_numpy(float)
        x = x[x > (0 if not (x < 0).any() else -1e8)]
        y = x[len(x)//2:]
        if usable(y):
            rho, _ = spearmanr(np.arange(len(y)), y)
            rhos.append(rho)
            diffs_bw.append(int(record_flags(y).sum()) - int(record_flags(-y).sum()))
    print(f"  {dom:5s} 2nd half ({len(rhos)} runs): median_spearman={np.median(rhos):+.3f}, mean_spearman={np.mean(rhos):+.3f}, frac_pos_rho={np.mean(np.array(rhos)>0):.2f}, mean(b-w)={np.mean(diffs_bw):+.2f}")

# 4. Autoresearch owner-clustered drift test & 2nd half!
print("\n=== 4. Autoresearch: owner-clustered drift test (1 run per owner / owner-level sign flip) ===")
df_a = pd.read_csv(REPO / "data/autoresearch_scores.csv", float_precision="round_trip")
A_raw = {k: g.neg_val_bpb.to_numpy(float) for k, g in df_a.groupby("log")}
A_nf = {k: x[x > -1e8] for k, x in A_raw.items() if usable(x[x > -1e8])}
cens_nf = {k for k, x in A_nf.items() if record_flags(x).sum() / len(x) > 1/3 or "tree.tsv" in k}
def shift(x):
    a, b = np.maximum.accumulate(x)[:-1], np.minimum.accumulate(x[::-1])[::-1][1:]
    return bool((b > a)[2:-2].any())
shifts = {k for k, x in A_nf.items() if shift(x)}

# Group by owner: sum (b - w) per owner, then sign-flip owners!
for label, keys in [
    ("All 79", list(A_nf.keys())),
    ("Minus censored (72)", [k for k in A_nf if k not in cens_nf]),
    ("Minus cens & shift (51)", [k for k in A_nf if k not in cens_nf and k not in shifts]),
]:
    by_own = {}
    by_own_2nd = {}
    for k in keys:
        own = k.split("/")[0]
        x = A_nf[k]
        d = int(record_flags(x).sum()) - int(record_flags(-x).sum())
        by_own[own] = by_own.get(own, 0) + d
        y = x[len(x)//2:]
        if usable(y):
            d2 = int(record_flags(y).sum()) - int(record_flags(-y).sum())
            by_own_2nd[own] = by_own_2nd.get(own, 0) + d2
    vals = np.array(list(by_own.values()))
    s = rng.choice([-1, 1], (50000, len(vals)))
    p_own = float((np.sum((s * vals).sum(1) >= vals.sum() - 1e-12) + 1) / 50001)
    vals2 = np.array(list(by_own_2nd.values()))
    s2 = rng.choice([-1, 1], (50000, len(vals2)))
    p_own2 = float((np.sum((s2 * vals2).sum(1) >= vals2.sum() - 1e-12) + 1) / 50001)
    print(f"  {label:25s}: owners={len(vals):2d}, owner_sum_diff={vals.sum():4d}, cluster_p={p_own:.4g} | 2nd_half owners={len(vals2):2d}, sum_diff={vals2.sum():4d}, cluster_p={p_own2:.4g}")

# 5. Inspect causal_runs.json trajectories in detail
print("\n=== 5. Causal runs inspection ===")
causal = json.load(open(REPO / "data/causal_runs.json"))
for arm in ("asis", "patched"):
    runs = [d for d in causal if d["arm"] == arm]
    first_scores = [d["scores"][0] for d in runs]
    mean_scores = [np.mean(d["scores"]) for d in runs]
    max_scores = [np.max(d["scores"]) for d in runs]
    min_scores = [np.min(d["scores"]) for d in runs]
    last_scores = [d["scores"][-1] for d in runs]
    # Check slope of score vs index
    rhos = [spearmanr(np.arange(len(d["scores"])), d["scores"])[0] for d in runs]
    # Check unique count (any ties?)
    ties = sum(len(d["scores"]) - len(set(d["scores"])) for d in runs)
    print(f"  {arm:8s}: n_runs={len(runs)}, ties={ties}, med_first={np.median(first_scores):.3f}, med_mean={np.median(mean_scores):.3f}, "
          f"med_min={np.median(min_scores):.3f}, med_max={np.median(max_scores):.3f}, med_last={np.median(last_scores):.3f}, med_spearman={np.median(rhos):+.3f}")
    # Also check 2nd half of causal runs!
    X2 = [np.array(d["scores"][len(d["scores"])//2:]) for d in runs]
    dt2 = drift_test(X2)
    print(f"    2nd half ({len(X2)} runs x 45): bests={dt2.bests}, worsts={dt2.worsts}, drift_p={dt2.p:.4g}")
