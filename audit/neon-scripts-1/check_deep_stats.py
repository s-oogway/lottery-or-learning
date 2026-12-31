"""Deep statistical checks on EvoTrace failure filtering, second half by domain, autoresearch censoring/clustering, and float precision."""
import math
import pathlib
import numpy as np
import pandas as pd
import sys

REPO = pathlib.Path("/private/tmp/claude-501/s/616614095551/scratchpad/audit/repo")
sys.path.insert(0, str(REPO / "src"))
from lottery_or_learning import lottery_test, drift_test, record_flags, record_probs, poisson_binomial_pmf

DATA = REPO / "data"

def usable(x):
    return len(x) >= 20 and len(np.unique(x)) >= 5

# 1. Check the 121 EvoTrace runs and why 10 are excluded
print("=== 1. All 121 EvoTrace runs: why 10 (or 11) excluded ===")
df = pd.read_csv(DATA / "evotrace_scores.csv", float_precision="round_trip")
df["key"] = df.backend + "/" + df.run
for k, g in df.groupby("key"):
    q = g[(g.migrant == 0) & (g.seed == 0) & g.score.notna()]
    x = q.score.to_numpy(float)
    xf = x[x > (0 if not (x < 0).any() else -1e8)]
    if not usable(x) or not usable(xf):
        print(f"  {k:75s} | total={len(g):3d} nonseed_nonmig_notna={len(q):3d} dist={len(np.unique(x)):2d} | nofail={len(xf):3d} dist_nf={len(np.unique(xf)):2d} | min={x.min() if len(x) else None} max={x.max() if len(x) else None}")

# 2. Check the failure-dropping rule x > (0 if not (x < 0).any() else -1e8) on EvoTrace!
print("\n=== 2. Check EvoTrace failure-dropping rule on every run ===")
q = df[(df.migrant == 0) & (df.seed == 0) & df.score.notna()]
weird = []
for k, g in q.groupby("key"):
    x = g.score.to_numpy(float)
    has_neg = (x < 0).any()
    has_zero = (x == 0).any()
    has_huge_neg = (x <= -1e8).any()
    # Check status column!
    statuses = g["status"].value_counts().to_dict()
    if has_neg and has_zero:
        weird.append((k, "BOTH neg and zero", int((x < 0).sum()), int((x == 0).sum()), int((x <= -1e8).sum()), float(x.min()), float(x.max()), statuses))
    elif has_neg and not has_huge_neg:
        weird.append((k, "neg without -1e8", int((x < 0).sum()), int((x == 0).sum()), 0, float(x.min()), float(x.max()), statuses))
for w in weird:
    print(" ", w)
print("Unique status values in evotrace_scores.csv:", df["status"].value_counts().to_dict())

# 3. Check float_precision difference on shinkaevolve
print("\n=== 3. Float precision difference on evotrace_scores.csv ===")
df_def = pd.read_csv(DATA / "evotrace_scores.csv")
df_rt = pd.read_csv(DATA / "evotrace_scores.csv", float_precision="round_trip")
diff_mask = (df_def.score.fillna(-999) != df_rt.score.fillna(-999))
print(f"Rows where default vs round_trip float differs: {diff_mask.sum()}")
if diff_mask.sum() > 0:
    sub = df_rt[diff_mask][["backend", "run", "iteration", "score"]].copy()
    sub["def_score"] = df_def[diff_mask]["score"]
    # Check which runs have different unique counts
    for k in (df_rt.backend + "/" + df_rt.run).unique():
        m1 = (df_def.backend + "/" + df_def.run == k) & (df_def.migrant == 0) & (df_def.seed == 0) & df_def.score.notna()
        m2 = (df_rt.backend + "/" + df_rt.run == k) & (df_rt.migrant == 0) & (df_rt.seed == 0) & df_rt.score.notna()
        x1, x2 = df_def[m1].score.to_numpy(float), df_rt[m2].score.to_numpy(float)
        if len(x1) > 0 and (len(np.unique(x1)) != len(np.unique(x2)) or lottery_test(x1).records != lottery_test(x2).records):
            print(f"  DIFF in {k}: def(uniq={len(np.unique(x1))}, rec={lottery_test(x1).records}, exp={lottery_test(x1).expected:.4f}) vs rt(uniq={len(np.unique(x2))}, rec={lottery_test(x2).records}, exp={lottery_test(x2).expected:.4f})")

# 4. EvoTrace SECOND HALF broken down by domain (math vs ALE) and backend, AND with vs without index-0!
print("\n=== 4. EvoTrace 2nd half (drop first 50%, failures dropped) by domain & backend ===")
for label, cond in [
    ("3 working ALL", lambda b, p: b != "shinkaevolve"),
    ("3 working MATH", lambda b, p: b != "shinkaevolve" and not p.startswith("ahc")),
    ("3 working ALE", lambda b, p: b != "shinkaevolve" and p.startswith("ahc")),
    ("gepa MATH", lambda b, p: b == "gepa_native" and not p.startswith("ahc")),
    ("gepa ALE", lambda b, p: b == "gepa_native" and p.startswith("ahc")),
    ("openevolve MATH", lambda b, p: b == "openevolve_native" and not p.startswith("ahc")),
    ("openevolve ALE", lambda b, p: b == "openevolve_native" and p.startswith("ahc")),
    ("evox MATH", lambda b, p: b == "evox" and not p.startswith("ahc")),
    ("evox ALE", lambda b, p: b == "evox" and p.startswith("ahc")),
]:
    runs = []
    for (b, r), g in q.groupby(["backend", "run"]):
        prob = g.problem.iloc[0]
        if not cond(b, prob):
            continue
        x = g.score.to_numpy(float)
        x = x[x > (0 if not (x < 0).any() else -1e8)]
        y = x[len(x)//2:]
        if usable(y):
            runs.append(y)
    if not runs:
        continue
    dt = drift_test(runs)
    rb = dt.bests / sum(lottery_test(y).expected for y in runs)
    rw = dt.worsts / sum(lottery_test(-y).expected for y in runs)
    # Also check pooled lottery p_more in 2nd half!
    pmf = poisson_binomial_pmf(np.concatenate([record_probs(y) for y in runs]))
    p_lot = float(pmf[dt.bests:].sum())
    # Also check: how many runs actually improved over their 1st half max (H2)?
    win2 = 0
    exp_win2 = 0.0
    for (b, r), g in q.groupby(["backend", "run"]):
        prob = g.problem.iloc[0]
        if not cond(b, prob):
            continue
        x = g.score.to_numpy(float)
        x = x[x > (0 if not (x < 0).any() else -1e8)]
        if usable(x):
            n = len(x) // 2
            if x[n:].max() > x[:n].max():
                win2 += 1
            from lottery_or_learning import p_second_part_wins
            exp_win2 += p_second_part_wins(x, n)
    print(f"  {label:18s}: runs={dt.runs:2d}, b={dt.bests:3d} (post0={dt.bests-dt.runs:3d}), w={dt.worsts:3d} (post0={dt.worsts-dt.runs:3d}), "
          f"rb={rb:.3f} (lot_p={p_lot:.4g}), rw={rw:.3f}, drift_p={dt.p:.4g} | H2_win2={win2} (exp {exp_win2:.1f})")

# 5. Check autoresearch censored logs, owner clustering, level-shift + censored combined!
print("\n=== 5. Autoresearch deep dive: censored, level-shift, owner clustering ===")
df_a = pd.read_csv(DATA / "autoresearch_scores.csv", float_precision="round_trip")
A_raw = {k: g.neg_val_bpb.to_numpy(float) for k, g in df_a.groupby("log")}
A_nf = {k: x[x > -1e8] for k, x in A_raw.items() if usable(x[x > -1e8])}
print(f"Autoresearch usable after dropping failures: {len(A_nf)}")
owners = pd.Series([k.split("/")[0] for k in A_nf]).value_counts()
print(f"Unique owners in 79 logs: {len(owners)}; top 10 owners:", owners.head(10).to_dict())

def shift(x):
    a, b = np.maximum.accumulate(x)[:-1], np.minimum.accumulate(x[::-1])[::-1][1:]
    return bool((b > a)[2:-2].any())

cens = {k for k, x in A_raw.items() if record_flags(x).sum() / len(x) > 1/3 or "tree.tsv" in k}
cens_nf = {k for k, x in A_nf.items() if record_flags(x).sum() / len(x) > 1/3 or "tree.tsv" in k}
shifts = {k for k, x in A_nf.items() if shift(x)}
print(f"Censored (raw): {len(cens)}, Censored (nofail): {len(cens_nf)}, Level-shift (nofail): {len(shifts)}, Overlap(cens_nf & shift): {len(cens_nf & shifts)}")

for label, sub_keys in [
    ("All 79 (nofail)", list(A_nf.keys())),
    ("Minus censored (nofail)", [k for k in A_nf if k not in cens_nf]),
    ("Minus level-shift", [k for k in A_nf if k not in shifts]),
    ("Minus BOTH censored & shift", [k for k in A_nf if k not in cens_nf and k not in shifts]),
]:
    X = [A_nf[k] for k in sub_keys]
    dt = drift_test(X)
    rb = dt.bests / sum(lottery_test(x).expected for x in X)
    rw = dt.worsts / sum(lottery_test(-x).expected for x in X)
    lrej = sum(lottery_test(x).p_more < 0.05 for x in X)
    # Also 2nd half
    X2 = [x[len(x)//2:] for x in X if usable(x[len(x)//2:])]
    dt2 = drift_test(X2)
    print(f"  {label:30s}: runs={dt.runs:2d}, lot_rej={lrej:2d}, rb={rb:.3f}, rw={rw:.3f}, drift_p={dt.p:.3g} | 2nd half ({dt2.runs}): b={dt2.bests}, w={dt2.worsts}, p={dt2.p:.3g}")

# Check lengths of EvoTrace runs vs Autoresearch runs (README says "about 50 tries" for EvoTrace 2nd half)
print("\n=== 6. Run lengths (for 'about 50 tries' check) ===")
evo_lens_all = [len(g) for (b, r), g in q.groupby(["backend", "run"]) if b != "shinkaevolve"]
evo_lens_nf = []
evo_2nd_lens = []
for (b, r), g in q.groupby(["backend", "run"]):
    if b == "shinkaevolve":
        continue
    x = g.score.to_numpy(float)
    x = x[x > (0 if not (x < 0).any() else -1e8)]
    if usable(x):
        evo_lens_nf.append(len(x))
    y = x[len(x)//2:]
    if usable(y):
        evo_2nd_lens.append(len(y))
print(f"EvoTrace 3 working (nofail): N_runs={len(evo_lens_nf)}, median len={np.median(evo_lens_nf)}, mean={np.mean(evo_lens_nf):.1f}, min={min(evo_lens_nf)}, max={max(evo_lens_nf)}")
print(f"EvoTrace 3 working 2nd half (87 runs): median len={np.median(evo_2nd_lens)}, mean={np.mean(evo_2nd_lens):.1f}, min={min(evo_2nd_lens)}, max={max(evo_2nd_lens)}")
auto_lens_nf = [len(x) for x in A_nf.values()]
auto_2nd_lens = [len(x[len(x)//2:]) for x in A_nf.values() if usable(x[len(x)//2:])]
print(f"Autoresearch (79 runs): median len={np.median(auto_lens_nf)}, mean={np.mean(auto_lens_nf):.1f}, min={min(auto_lens_nf)}, max={max(auto_lens_nf)}")
print(f"Autoresearch 2nd half (68 runs): median len={np.median(auto_2nd_lens)}, mean={np.mean(auto_2nd_lens):.1f}, min={min(auto_2nd_lens)}, max={max(auto_2nd_lens)}")
