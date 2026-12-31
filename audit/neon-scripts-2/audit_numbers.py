"""Independent recomputation of ALL numbers from repo/data/ and verification against repo/results/ and README.md."""
import itertools
import json
import math
import pathlib
import numpy as np
import pandas as pd

ROOT = pathlib.Path(__file__).resolve().parents[1]
DATA = ROOT / "repo/data"
RES = ROOT / "repo/results"

# --- Independent implementations (do not import from repo/src) ---
def ind_record_flags(x):
    x = np.asarray(x, dtype=float)
    assert not np.isnan(x).any()
    flags = np.zeros(len(x), dtype=bool)
    best = -math.inf
    for i, v in enumerate(x):
        if i == 0 or v > best:
            flags[i] = True
            best = v
    return flags

def ind_record_probs(x):
    vals, counts = np.unique(np.asarray(x, dtype=float), return_counts=True)
    # descending cumulative sum
    ge = np.cumsum(counts[::-1])[::-1]
    return counts / ge

def ind_pb_pmf(ps):
    pmf = np.array([1.0], dtype=float)
    for q in ps:
        pmf = np.convolve(pmf, [1.0 - q, q])
    return pmf

def ind_lottery(x):
    f = ind_record_flags(x)
    r = int(f.sum())
    ps = ind_record_probs(x)
    pmf = ind_pb_pmf(ps)
    return dict(n=len(x), r=r, exp=float(ps.sum()), ratio=r / float(ps.sum()),
                p_more=float(min(1.0, pmf[r:].sum())), p_fewer=float(min(1.0, pmf[:r+1].sum())), ps=ps)

def ind_split_records(x):
    best = -math.inf
    copies = 0
    tot = 0.0
    for v in np.asarray(x, dtype=float):
        if v > best:
            best = v
            copies = 1
            tot += 1.0
        elif v == best:
            copies += 1
            tot += 1.0 / copies
    return tot

def ind_drift(runs, draws=100_000, seed=0):
    d = np.array([ind_split_records(x) - ind_split_records(-np.asarray(x, float)) for x in runs])
    if len(d) <= 16:
        signs = np.array(list(itertools.product((1, -1), repeat=len(d))))
        p = float(np.mean(signs @ d >= d.sum() - 1e-9))
    else:
        signs = np.random.default_rng(seed).choice([-1, 1], (draws, len(d)))
        p = float((np.sum(signs @ d >= d.sum() - 1e-9) + 1) / (draws + 1))
    bests = sum(int(ind_record_flags(x).sum()) for x in runs)
    worsts = sum(int(ind_record_flags(-np.asarray(x, float)).sum()) for x in runs)
    exp_b = sum(ind_lottery(x)["exp"] for x in runs)
    exp_w = sum(ind_lottery(-np.asarray(x, float))["exp"] for x in runs)
    return dict(runs=len(runs), bests=bests, worsts=worsts, ratio_best=bests/exp_b, ratio_worst=worsts/exp_w,
                excess=float(d.sum()), p=p, lottery_reject=sum(ind_lottery(x)["p_more"] < 0.05 for x in runs))

def usable(x):
    return len(x) >= 20 and len(np.unique(x)) >= 5

def shift(x):
    a = np.maximum.accumulate(x)[:-1]
    b = np.minimum.accumulate(x[::-1])[::-1][1:]
    return bool((b > a)[2:-2].any())

# --- 1. EvoTrace ---
print("=== 1. EvoTrace (failures dropped, seed=0, migrant=0) ===")
et = pd.read_csv(DATA / "evotrace_scores.csv", float_precision="round_trip")
print(f"evotrace_scores.csv columns: {list(et.columns)}, total rows: {len(et)}")
print(f"  migrant==1 rows: {(et['migrant']==1).sum()}, seed==1 rows: {(et['seed']==1).sum()}, NaN scores: {et['score'].isna().sum()}")
et_clean = et[(et["migrant"] == 0) & (et["seed"] == 0) & et["score"].notna()]
et_runs = {}
et_meta = {}
for (b, r), g in et_clean.groupby(["backend", "run"]):
    x = g["score"].to_numpy(float)
    xf = x[x > (0 if not (x < 0).any() else -1e8)]
    if usable(xf):
        et_runs[(b, r)] = xf
        et_meta[(b, r)] = (b, g["problem"].iloc[0], g["model"].iloc[0], "ALE" if g["problem"].iloc[0].startswith("ahc") else "math")

for b in sorted({k[0] for k in et_runs}):
    xs = [x for k, x in et_runs.items() if k[0] == b]
    res = ind_drift(xs)
    print(f"  {b:20s}: runs={res['runs']:2d}, rb={res['ratio_best']:.4f}, rw={res['ratio_worst']:.4f}, b={res['bests']}, w={res['worsts']}, exc={res['excess']:.3f}, p={res['p']:.6g}, rej={res['lottery_reject']}")

# EvoX drop first 25%
evox_all = [x for k, x in et_runs.items() if k[0] == "evox"]
evox_q25 = [x[int(len(x)*0.25):] for x in evox_all if usable(x[int(len(x)*0.25):])]
r_evox25 = ind_drift(evox_q25)
print(f"  evox drop 25%       : runs={r_evox25['runs']:2d}, rb={r_evox25['ratio_best']:.4f}, rw={r_evox25['ratio_worst']:.4f}, b={r_evox25['bests']}, w={r_evox25['worsts']}, p={r_evox25['p']:.6g}")

# Working backends second half: math vs ALE vs pooled
working = [(k, x) for k, x in et_runs.items() if "shinka" not in k[0]]
for label, pred in [("3 working all", lambda m: True), ("3 working math", lambda m: m[3] == "math"), ("3 working ALE", lambda m: m[3] == "ALE")]:
    xs_full = [x for k, x in working if pred(et_meta[k])]
    xs_half = [x[int(len(x)*0.5):] for x in xs_full if usable(x[int(len(x)*0.5):])]
    rh = ind_drift(xs_half)
    med_len = float(np.median([len(x) for x in xs_half]))
    # Also check strict records excluding index 0
    b_excl0 = rh["bests"] - rh["runs"]
    w_excl0 = rh["worsts"] - rh["runs"]
    print(f"  {label:16s} 2nd half: runs={rh['runs']:2d}, med_len={med_len:.1f}, b={rh['bests']} (excl0={b_excl0}), w={rh['worsts']} (excl0={w_excl0}), rb={rh['ratio_best']:.4f}, rw={rh['ratio_worst']:.4f}, exc={rh['excess']:.3f}, p={rh['p']:.6g}")

# --- 2. Autoresearch ---
print("\n=== 2. Autoresearch ===")
ar = pd.read_csv(DATA / "autoresearch_scores.csv", float_precision="round_trip")
print(f"autoresearch_scores.csv columns: {list(ar.columns)}, total rows: {len(ar)}")
ar_all = {}
for k, g in ar.groupby("log"):
    x = g["neg_val_bpb"].to_numpy(float)
    xf = x[x > -1e8]
    if usable(xf):
        ar_all[k] = xf

kept_only = {k for k, x in ar_all.items() if ind_record_flags(x).sum() / len(x) > 1/3 or "tree.tsv" in k}
shifted = {k for k, x in ar_all.items() if shift(x)}
both = kept_only & shifted
ar_clean = {k: x for k, x in ar_all.items() if k not in kept_only and k not in shifted}
owners_all = {k.split("/")[0] for k in ar_all}
owners_clean = {k.split("/")[0] for k in ar_clean}
print(f"  usable={len(ar_all)}, owners={len(owners_all)}, kept_only={len(kept_only)}, level_shift={len(shifted)}, both={len(both)}, clean={len(ar_clean)}, clean_owners={len(owners_clean)}")
r_ar_all = ind_drift(list(ar_all.values()))
r_ar_clean = ind_drift(list(ar_clean.values()))
print(f"  all  : runs={r_ar_all['runs']}, rb={r_ar_all['ratio_best']:.4f}, rw={r_ar_all['ratio_worst']:.4f}, p={r_ar_all['p']:.6g}, rej={r_ar_all['lottery_reject']}")
print(f"  clean: runs={r_ar_clean['runs']}, rb={r_ar_clean['ratio_best']:.4f}, rw={r_ar_clean['ratio_worst']:.4f}, b={r_ar_clean['bests']}, w={r_ar_clean['worsts']}, p={r_ar_clean['p']:.6g}, rej={r_ar_clean['lottery_reject']}")

# Owner-clustered p-value on clean autoresearch
q_own = {}
for k, x in ar_clean.items():
    q_own.setdefault(k.split("/")[0], []).append(ind_split_records(x) - ind_split_records(-x))
d_own = np.array([np.mean(v) for v in q_own.values()])
# exact enumeration? 2^22 = 4,194,304 -> fast enough to do EXACT!
# Do exact enumeration in chunks for 22 owners!
n_own = len(d_own)
exact_cnt = 0
tot_flips = 1 << n_own
obs_sum = d_own.sum()
# vectorized exact enumeration over 2^22: split into 2^11 x 2^11
half1 = np.array(list(itertools.product((1, -1), repeat=11))) @ d_own[:11]
half2 = np.array(list(itertools.product((1, -1), repeat=n_own - 11))) @ d_own[11:]
half2.sort()
# count pairs h1 + h2 >= obs_sum - 1e-9
idx = np.searchsorted(half2, obs_sum - 1e-9 - half1, side="left")
exact_cnt = int(np.sum(len(half2) - idx))
exact_p_own = exact_cnt / tot_flips
print(f"  clean one-vote-per-owner ({n_own} owners): EXACT p = {exact_p_own:.6f} ({exact_cnt}/{tot_flips})")

# Also check EXACT p-values for EvoTrace shinkaevolve (17 runs) and causal (20 runs) and evox (26 runs)
print("\n=== 3. Exact sign-flip p-values vs MC p-values in results/ ===")
def exact_signflip_p(d):
    k = len(d)
    h = k // 2
    s1 = np.array(list(itertools.product((1, -1), repeat=h))) @ d[:h]
    s2 = np.array(list(itertools.product((1, -1), repeat=k - h))) @ d[h:]
    s2.sort()
    obs = d.sum()
    idx = np.searchsorted(s2, obs - 1e-9 - s1, side="left")
    return int(np.sum(len(s2) - idx)) / (1 << k)

for label, xs in [
    ("EvoTrace shinkaevolve (17)", [x for k, x in et_runs.items() if k[0] == "shinkaevolve"]),
    ("EvoTrace evox (26)", [x for k, x in et_runs.items() if k[0] == "evox"]),
    ("EvoTrace evox drop25 (25)", evox_q25),
    ("EvoTrace gepa_native (28)", [x for k, x in et_runs.items() if k[0] == "gepa_native"]),
]:
    if len(xs) <= 28:
        d = np.array([ind_split_records(x) - ind_split_records(-x) for x in xs])
        if len(xs) <= 26:
            ep = exact_signflip_p(d)
            print(f"  {label:30s}: exact p = {ep:.6f}")

# --- 4. FrugalEvo ---
print("\n=== 4. FrugalEvo ShinkaEvolve ===")
fg = pd.read_csv(DATA / "frugalevo_shinka_scores.csv", float_precision="round_trip")
fg_ok = fg[fg["correct"].astype(str) == "True"].copy()
fg_ok["score"] = pd.to_numeric(fg_ok["score"], errors="coerce")
fg_ok = fg_ok[np.isfinite(fg_ok["score"])]
fg_runs = [g["score"].to_numpy(float) for _, g in fg_ok.groupby("log") if usable(g["score"].to_numpy(float))]
r_fg = ind_drift(fg_runs)
print(f"  FrugalEvo working: runs={r_fg['runs']}, rb={r_fg['ratio_best']:.4f}, rw={r_fg['ratio_worst']:.4f}, b={r_fg['bests']}, w={r_fg['worsts']}, p={r_fg['p']:.6g}, rej={r_fg['lottery_reject']}")

# --- 5. Causal test ---
print("\n=== 5. Causal test (causal_runs.json) ===")
cd = json.load(open(DATA / "causal_runs.json"))
by = {(r["arm"], r["seed"]): r for r in cd}
seeds = sorted({s for a, s in by if ("asis", s) in by and ("patched", s) in by})
print(f"  paired seeds: {len(seeds)}")
for arm in ("asis", "patched"):
    xs = [np.array(by[arm, s]["scores"], float) for s in seeds]
    any_nan = any(not np.all(np.isfinite(x)) for x in xs)
    tot_n = sum(by[arm, s]["n"] for s in seeds)
    tot_c = sum(by[arm, s]["correct"] for s in seeds)
    tot_rp = sum(by[arm, s]["random_parent_msgs"] for s in seeds)
    dr = ind_drift(xs)
    d_vec = np.array([ind_split_records(x) - ind_split_records(-x) for x in xs])
    ep = exact_signflip_p(d_vec)
    med_best = float(np.median([x.max() for x in xs]))
    print(f"  {arm:8s}: n={tot_n}, correct={tot_c}, rand_parent={tot_rp}, any_nonfinite={any_nan}, rb={dr['ratio_best']:.4f}, rw={dr['ratio_worst']:.4f}, rej={dr['lottery_reject']}/20, med_best={med_best:.4f}, drift_p_exact={ep:.6g}")
b_a = np.array([max(by["asis", s]["scores"]) for s in seeds])
b_p = np.array([max(by["patched", s]["scores"]) for s in seeds])
print(f"  patched best > asis best: {int((b_p > b_a).sum())}/{len(seeds)}")

# --- 6. Calibration ---
print("\n=== 6. Calibration (working EvoTrace) ===")
et_runs_df = pd.read_csv(RES / "evotrace_runs.csv")
w_df = et_runs_df[et_runs_df["backend"] != "shinkaevolve"]
low_bin = w_df[w_df["forecast"] <= 0.4]
print(f"  low bin (<=0.4): n={len(low_bin)}, mean_forecast={low_bin['forecast'].mean():.4f}, actual={low_bin['win2'].mean():.4f} ({low_bin['win2'].sum()}/{len(low_bin)})")

# --- 7. Total public runs ---
print("\n=== 7. Total public runs ===")
print(f"  Cleaned total (51 autoresearch + 110 EvoTrace + 46 FrugalEvo): {len(ar_clean) + len(et_runs) + len(fg_runs)}")
print(f"  Unfiltered usable (79 autoresearch + 110 EvoTrace + 46 FrugalEvo): {len(ar_all) + len(et_runs) + len(fg_runs)}")
