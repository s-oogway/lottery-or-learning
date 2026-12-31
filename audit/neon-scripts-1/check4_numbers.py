"""Independent recomputation of ALL numbers in README.md, drafts, and results/ from repo/data/."""
import json
import math
import pathlib
import numpy as np
import pandas as pd

DATA = pathlib.Path("/private/tmp/claude-501/s/616614095551/scratchpad/audit/repo/data")
RES = pathlib.Path("/private/tmp/claude-501/s/616614095551/scratchpad/audit/repo/results")

# ---- Independent statistical implementations (NOT importing repo/src) ----

def my_records(x):
    x = np.asarray(x, dtype=float)
    flags = np.zeros(len(x), dtype=bool)
    if len(x) == 0:
        return flags
    m = -math.inf
    for i, v in enumerate(x):
        if i == 0 or v > m:
            flags[i] = True
            m = v
    return flags

def my_record_probs(x):
    vals, counts = np.unique(np.asarray(x, dtype=float), return_counts=True)
    probs = []
    rem = int(counts.sum())
    for c in counts:
        probs.append(c / rem)
        rem -= int(c)
    return np.array(probs, dtype=float)

def my_pb_pmf(probs):
    pmf = np.array([1.0], dtype=float)
    for p in probs:
        pmf = np.convolve(pmf, [1.0 - p, p])
    return pmf

def my_lottery_test(x):
    x = np.asarray(x, dtype=float)
    r = int(my_records(x).sum())
    p = my_record_probs(x)
    pmf = my_pb_pmf(p)
    exp = float(p.sum())
    p_more = float(min(1.0, pmf[r:].sum()))
    p_fewer = float(min(1.0, pmf[:r+1].sum()))
    return dict(n=len(x), r=r, exp=exp, ratio=r/exp, p_more=p_more, p_fewer=p_fewer)

def my_drift_test(runs):
    bests = 0
    worsts = 0
    diffs = []
    for x in runs:
        x = np.asarray(x, dtype=float)
        b = int(my_records(x).sum())
        w = int(my_records(-x).sum())
        bests += b
        worsts += w
        diffs.append(b - w)
    # Exact DP for P(sum S_i d_i >= sum d_i)
    pmf = {0: 1.0}
    for d in diffs:
        nxt = {}
        for v, prob in pmf.items():
            nxt[v + d] = nxt.get(v + d, 0.0) + prob * 0.5
            nxt[v - d] = nxt.get(v - d, 0.0) + prob * 0.5
        pmf = nxt
    obs = sum(diffs)
    p = min(1.0, sum(prob for v, prob in pmf.items() if v >= obs))
    # Also compute tie-adjusted sign-flip p-value (exact or MC if >20 runs)
    adj_diffs = []
    exp_b_tot = 0.0
    exp_w_tot = 0.0
    for x in runs:
        rb = my_lottery_test(x)
        rw = my_lottery_test(-np.asarray(x, float))
        exp_b_tot += rb["exp"]
        exp_w_tot += rw["exp"]
        adj_diffs.append((rb["r"] - rb["exp"]) - (rw["r"] - rw["exp"]))
    rng = np.random.default_rng(12345)
    adj_arr = np.array(adj_diffs)
    if len(adj_arr) <= 18:
        # exact enumeration
        import itertools
        obs_a = adj_arr.sum()
        cnt = 0
        tot = 1 << len(adj_arr)
        for signs in itertools.product((-1, 1), repeat=len(adj_arr)):
            if np.dot(signs, adj_arr) >= obs_a - 1e-12:
                cnt += 1
        p_adj = cnt / tot
    else:
        s = rng.choice([-1, 1], size=(100000, len(adj_arr)))
        p_adj = float((np.sum((s * adj_arr).sum(1) >= adj_arr.sum() - 1e-12) + 1) / 100001)
    return dict(
        runs=len(runs),
        bests=bests,
        worsts=worsts,
        ratio_best=bests / exp_b_tot if exp_b_tot else float("nan"),
        ratio_worst=worsts / exp_w_tot if exp_w_tot else float("nan"),
        exp_b_tot=exp_b_tot,
        exp_w_tot=exp_w_tot,
        p=p,
        p_adj=p_adj,
    )

def usable(x):
    return len(x) >= 20 and len(np.unique(x)) >= 5

def has_level_shift(x):
    a = np.maximum.accumulate(x)[:-1]
    b = np.minimum.accumulate(x[::-1])[::-1][1:]
    return bool((b > a)[2:-2].any())

# ---- 1. EvoTrace ----
print("==================== EVOTRACE ====================")
df_evo = pd.read_csv(DATA / "evotrace_scores.csv", float_precision="round_trip")
df_evo["key"] = df_evo["backend"] + "/" + df_evo["run"]
print(f"Total rows in evotrace_scores.csv: {len(df_evo)}, unique runs: {df_evo['key'].nunique()}")
print("Runs per backend (raw):", df_evo.groupby("backend")["key"].nunique().to_dict())
print("ShinkaEvolve total rows:", len(df_evo[df_evo.backend == "shinkaevolve"]),
      "seed==1 rows:", len(df_evo[(df_evo.backend == "shinkaevolve") & (df_evo.seed == 1)]),
      "seed==0 rows:", len(df_evo[(df_evo.backend == "shinkaevolve") & (df_evo.seed == 0)]),
      "migrant==1 rows:", len(df_evo[(df_evo.backend == "shinkaevolve") & (df_evo.migrant == 1)]))

# Check which EvoTrace runs are excluded by usable() WITH failures vs WITHOUT failures
q_all = df_evo[(df_evo.migrant == 0) & (df_evo.seed == 0) & df_evo.score.notna()]
print("\nExcluded runs (WITH failures included):")
for k, g in q_all.groupby("key"):
    x = g.score.to_numpy(float)
    if not usable(x):
        print(f"  {k}: N={len(x)}, distinct={len(np.unique(x))}, vals={np.unique(x)[:6]}")

print("\nExcluded runs (AFTER dropping failures):")
runs_evo_nofail = {}
runs_evo_withfail = {}
for k, g in q_all.groupby("key"):
    x = g.score.to_numpy(float)
    if usable(x):
        runs_evo_withfail[k] = x
    xf = x[x > (0 if not (x < 0).any() else -1e8)]
    if usable(xf):
        runs_evo_nofail[k] = xf
    else:
        print(f"  {k}: raw N={len(x)}, nofail N={len(xf)}, distinct={len(np.unique(xf))}")

print(f"\nUsable EvoTrace runs: with failures = {len(runs_evo_withfail)}, without failures = {len(runs_evo_nofail)}")

for label, dataset in [("WITH failures (03_evotrace.py)", runs_evo_withfail), ("FAILURES DROPPED (11_drift_null/12_stress)", runs_evo_nofail)]:
    print(f"\n--- EvoTrace {label} ---")
    for b in ["evox", "gepa_native", "openevolve_native", "shinkaevolve", "3_working"]:
        if b == "3_working":
            sub = [v for k, v in dataset.items() if not k.startswith("shinka")]
        else:
            sub = [v for k, v in dataset.items() if k.startswith(b + "/")]
        dt = my_drift_test(sub)
        lrej = sum(my_lottery_test(x)["p_more"] < 0.05 for x in sub)
        print(f"  {b:20s}: runs={dt['runs']:2d}, lot_rej={lrej:2d}, ratio_best={dt['ratio_best']:.4f}, ratio_worst={dt['ratio_worst']:.4f}, "
              f"bests={dt['bests']:3d} (exp {dt['exp_b_tot']:.1f}), worsts={dt['worsts']:3d} (exp {dt['exp_w_tot']:.1f}), "
              f"drift_p={dt['p']:.6g}, drift_p_adj={dt['p_adj']:.6g}")

# Check drop first 25% and drop first 50% on EvoTrace (failures dropped)
print("\n--- EvoTrace Stress tests (failures dropped, matching 12_stress.py) ---")
for b in ["evox", "gepa_native", "openevolve_native", "shinkaevolve", "3_working"]:
    if b == "3_working":
        raw_sub = [v for k, v in runs_evo_nofail.items() if not k.startswith("shinka")]
        # Wait: in 12_stress.py, G appends BEFORE usable(x)! Check if that makes any difference!
        raw_sub_all = []
        for (bk, rn), g in q_all.groupby(["backend", "run"]):
            if bk == "shinkaevolve":
                continue
            x = g.score.to_numpy(float)
            raw_sub_all.append(x[x > (0 if not (x < 0).any() else -1e8)])
    else:
        raw_sub_all = []
        for (bk, rn), g in q_all.groupby(["backend", "run"]):
            if bk != b:
                continue
            x = g.score.to_numpy(float)
            raw_sub_all.append(x[x > (0 if not (x < 0).any() else -1e8)])
    for sname, fn in [
        ("all", lambda X: [x for x in X if usable(x)]),
        ("drop25", lambda X: [x[len(x)//4:] for x in X if usable(x[len(x)//4:])]),
        ("drop50", lambda X: [x[len(x)//2:] for x in X if usable(x[len(x)//2:])]),
        ("drop_shift", lambda X: [x for x in X if not has_level_shift(x) and usable(x)]),
    ]:
        Y = fn(raw_sub_all)
        dt = my_drift_test(Y)
        lrej = sum(my_lottery_test(x)["p_more"] < 0.05 for x in Y)
        print(f"  {b:18s} | {sname:10s}: runs={dt['runs']:2d}, lot_rej={lrej:2d}, rb={dt['ratio_best']:.4f}, rw={dt['ratio_worst']:.4f}, "
              f"b={dt['bests']:3d}, w={dt['worsts']:3d}, p={dt['p']:.6g}, p_adj={dt['p_adj']:.6g}")

# Check second-half WITH failures included vs dropped, and check H2_coinflip
print("\n--- Check EvoTrace H2 (2nd half beats 1st half) & calibration low bin ---")
t_evo = pd.read_csv(RES / "evotrace_runs.csv")
t_work = t_evo[t_evo.backend != "shinkaevolve"]
low_bin = t_work[(t_work.forecast > 0) & (t_work.forecast <= 0.4)]
print(f"Calibration low bin (0, 0.4] on working EvoTrace: n={len(low_bin)}, mean_forecast={low_bin.forecast.mean():.4f}, actual_win2={low_bin.win2.mean():.4f} ({low_bin.win2.sum()}/{len(low_bin)})")

# ---- 2. Autoresearch ----
print("\n==================== AUTORESEARCH ====================")
df_auto = pd.read_csv(DATA / "autoresearch_scores.csv", float_precision="round_trip")
auto_all = {k: g.neg_val_bpb.to_numpy(float) for k, g in df_auto.groupby("log")}
auto_nofail = {k: x[x > -1e8] for k, x in auto_all.items() if usable(x[x > -1e8])}
print(f"Autoresearch logs: all={len(auto_all)}, after dropping failures & usable={len(auto_nofail)}")
for label, ds in [("all (with -1e9 fails)", list(auto_all.values())), ("failures dropped", list(auto_nofail.values()))]:
    dt = my_drift_test(ds)
    lrej = sum(my_lottery_test(x)["p_more"] < 0.05 for x in ds)
    print(f"  {label:25s}: runs={dt['runs']}, lot_rej={lrej}, rb={dt['ratio_best']:.4f}, rw={dt['ratio_worst']:.4f}, "
          f"b={dt['bests']}, w={dt['worsts']}, p={dt['p']:.6g}, p_adj={dt['p_adj']:.6g}")

# Autoresearch stress (from raw auto_all after dropping -1e8, matching 12_stress.py)
auto_raw_nf = [x[x > -1e8] for x in auto_all.values()]
for sname, fn in [
    ("all", lambda X: [x for x in X if usable(x)]),
    ("drop25", lambda X: [x[len(x)//4:] for x in X if usable(x[len(x)//4:])]),
    ("drop50", lambda X: [x[len(x)//2:] for x in X if usable(x[len(x)//2:])]),
    ("drop_shift", lambda X: [x for x in X if not has_level_shift(x) and usable(x)]),
]:
    Y = fn(auto_raw_nf)
    dt = my_drift_test(Y)
    lrej = sum(my_lottery_test(x)["p_more"] < 0.05 for x in Y)
    print(f"  auto | {sname:10s}: runs={dt['runs']:2d}, lot_rej={lrej:2d}, rb={dt['ratio_best']:.4f}, rw={dt['ratio_worst']:.4f}, "
          f"b={dt['bests']:4d}, w={dt['worsts']:3d}, p={dt['p']:.6g}, p_adj={dt['p_adj']:.6g}")
print(f"  level-shift logs count in usable(auto_raw_nf): {sum(has_level_shift(x) for x in auto_raw_nf if usable(x))} of {sum(usable(x) for x in auto_raw_nf)}")

# Check censored autoresearch logs (> 1/3 records)
censored = [k for k, x in auto_all.items() if my_records(x).sum() / len(x) > 1/3 or "tree.tsv" in k]
print(f"  censored (>1/3 records or tree.tsv) in auto_all: {len(censored)}: {censored}")
auto_nocens_nf = [x[x > -1e8] for k, x in auto_all.items() if k not in censored and usable(x[x > -1e8])]
dt_nc = my_drift_test(auto_nocens_nf)
print(f"  auto minus censored (nofail): runs={dt_nc['runs']}, rb={dt_nc['ratio_best']:.4f}, rw={dt_nc['ratio_worst']:.4f}, p={dt_nc['p']:.6g}")

# ---- 3. FrugalEvo ShinkaEvolve ----
print("\n==================== FRUGALEVO SHINKAEVOLVE ====================")
df_fe = pd.read_csv(DATA / "frugalevo_shinka_scores.csv", float_precision="round_trip")
print(f"Total unique logs in frugalevo_shinka_scores.csv: {df_fe['log'].nunique()}")
# With failures mapped to -1e18 (like 07_positive_control.py)
fe_withfail = []
fe_nofail = []
for k, g in df_fe.groupby("log"):
    arr_wf = []
    arr_nf = []
    for c, s in zip(g["correct"], g["score"]):
        try:
            sv = float(s)
        except Exception:
            sv = float("nan")
        if str(c) == "True" and math.isfinite(sv):
            arr_wf.append(sv)
            arr_nf.append(sv)
        else:
            arr_wf.append(-1e18)
    arr_wf = np.array(arr_wf, float)
    arr_nf = np.array(arr_nf, float)
    if usable(arr_wf):
        fe_withfail.append(arr_wf)
    if usable(arr_nf):
        fe_nofail.append(arr_nf)
for label, ds in [("with failures (-1e18)", fe_withfail), ("correct==True only", fe_nofail)]:
    dt = my_drift_test(ds)
    lrej = sum(my_lottery_test(x)["p_more"] < 0.05 for x in ds)
    print(f"  {label:25s}: runs={dt['runs']}, lot_rej={lrej}, rb={dt['ratio_best']:.4f}, rw={dt['ratio_worst']:.4f}, "
          f"b={dt['bests']}, w={dt['worsts']}, p={dt['p']:.6g}, p_adj={dt['p_adj']:.6g}")

# ---- 4. Causal runs ----
print("\n==================== CAUSAL RUNS ====================")
causal = json.load(open(DATA / "causal_runs.json"))
print(f"Total entries in causal_runs.json: {len(causal)}")
by = {(d["arm"], d["seed"]): d for d in causal}
seeds = sorted({s for _, s in by})
print(f"Seeds: {seeds}")
for arm in ("asis", "patched"):
    X = [np.array(by[arm, s]["scores"], float) for s in seeds]
    dt = my_drift_test(X)
    lrej = sum(my_lottery_test(x)["p_more"] < 0.05 for x in X)
    n_tot = sum(by[arm, s]["n"] for s in seeds)
    c_tot = sum(by[arm, s]["correct"] for s in seeds)
    rp_tot = sum(by[arm, s]["random_parent_msgs"] for s in seeds)
    med_best = float(np.median([x.max() for x in X]))
    med_last = float(np.median([x[-1] for x in X]))
    # Pooled lottery p_more
    pmf_pool = my_pb_pmf(np.concatenate([my_record_probs(x) for x in X]))
    p_pool = float(pmf_pool[dt["bests"]:].sum())
    print(f"  {arm:8s}: runs={dt['runs']}, programs={n_tot}, correct={c_tot}, rnd_msgs={rp_tot}, "
          f"rb={dt['ratio_best']:.4f}, rw={dt['ratio_worst']:.4f}, lot_rej={lrej}/20, "
          f"lot_pool_p={p_pool:.4g}, drift_p={dt['p']:.6g}, med_best={med_best:.4f}, med_last={med_last:.4f}")

# Paired wins
best_wins = sum(max(by["patched", s]["scores"]) > max(by["asis", s]["scores"]) for s in seeds)
last_wins = sum(by["patched", s]["scores"][-1] > by["asis", s]["scores"][-1] for s in seeds)
ratio_wins = sum(my_lottery_test(by["patched", s]["scores"])["ratio"] > my_lottery_test(by["asis", s]["scores"])["ratio"] for s in seeds)
print(f"  Paired wins (patched > asis): best={best_wins}/20, last={last_wins}/20, ratio={ratio_wins}/20")

# Exact sign-flip p-values for causal paired diffs
import itertools
for metric_name, vals_p, vals_a in [
    ("ratio", [my_lottery_test(by["patched", s]["scores"])["ratio"] for s in seeds],
              [my_lottery_test(by["asis", s]["scores"])["ratio"] for s in seeds]),
    ("best", [max(by["patched", s]["scores"]) for s in seeds],
             [max(by["asis", s]["scores"]) for s in seeds]),
]:
    diffs = np.array(vals_p) - np.array(vals_a)
    obs = abs(diffs.mean())
    # Exact 2^20 = 1,048,576 enumeration!
    # Use binary vectorized blocks
    n = len(diffs)
    signs = ((np.arange(1 << n)[:, None] >> np.arange(n)) & 1) * 2 - 1
    means = np.abs((signs @ diffs) / n)
    p_exact_2s = float(np.mean(means >= obs - 1e-12))
    print(f"  Exact 2-sided sign-flip p for {metric_name}: mean_diff={diffs.mean():.4f}, p={p_exact_2s:.6g}")

# Total public runs check ("230+ public runs")
print("\n==================== PUBLIC RUNS COUNT ====================")
print(f"With failures: EvoTrace {len(runs_evo_withfail)} + Autoresearch {len(auto_all)} + FrugalEvo {len(fe_withfail)} = {len(runs_evo_withfail)+len(auto_all)+len(fe_withfail)}")
print(f"Failures dropped (figure.png): EvoTrace {len(runs_evo_nofail)} + Autoresearch {len(auto_nofail)} + FrugalEvo {len(fe_nofail)} = {len(runs_evo_nofail)+len(auto_nofail)+len(fe_nofail)}")
