"""Audit all 18 raw ShinkaEvolve runs in evotrace_shinka_raw/."""
import pathlib
import re
import json
from collections import Counter

RAW = pathlib.Path("/private/tmp/claude-501/s/616614095551/scratchpad/audit/evotrace_shinka_raw")
runs = sorted([p for p in RAW.iterdir() if p.is_dir()])
print(f"Total run directories: {len(runs)}")

print("\n=== Files inside each run directory ===")
for r in runs:
    files = sorted([f.name for f in r.iterdir()])
    print(f"  {r.name}: {files}")

print("\n=== Checking evaluate.py in all 18 runs ===")
for r in runs:
    ev = r / "evaluate.py"
    txt = ev.read_text(errors="replace")
    has_correct_json = "correct.json" in txt
    has_metrics_json = "metrics.json" in txt
    has_main = 'if __name__ == "__main__":' in txt
    # Extract tail after if __name__ == "__main__":
    idx = txt.rfind('if __name__ == "__main__":')
    tail = txt[idx:].strip() if idx != -1 else "<NO MAIN>"
    # Check what keys evaluate() returns
    returns_error = '"error"' in txt or "'error'" in txt
    returns_validity = '"validity"' in txt or "'validity'" in txt
    returns_judge = "judge_result" in txt
    returns_eval_result = "EvaluationResult" in txt
    print(f"  {r.name[:55]:55s} | main={has_main} metrics.json={has_metrics_json} correct.json={has_correct_json} | err_key={returns_error} val_key={returns_validity} judge={returns_judge} EvalRes={returns_eval_result}")

# Print unique __main__ tails across all 18 evaluate.py files
tails = Counter()
for r in runs:
    txt = (r / "evaluate.py").read_text(errors="replace")
    idx = txt.rfind('if __name__ == "__main__":')
    tail = txt[idx:].strip() if idx != -1 else "<NO MAIN>"
    tails[tail] += 1
print(f"\nUnique __main__ blocks across 18 evaluate.py files: {len(tails)}")
for t, cnt in tails.items():
    print(f"--- count={cnt} ---")
    print(t)

print("\n=== Detailed audit of evolution_run.log in all 18 runs ===")
pats = {
    "random_incorrect": r"No correct programs\. Randomly sampled incorrect program",
    "fix_mode_attempt": r"FIX MODE: Attempting",
    "fix_mode_using": r"FIX MODE: Using incorrect",
    "fix_prompt_gen": r"Generated FIX prompt",
    "normal_patch": r"Generated (?:diff|full|cross) patch",
    "valid_correct_true": r"has valid results - correct=True",
    "valid_correct_false": r"has valid results - correct=False",
    "any_correct_true": r"correct[=:]\s*True",
    "any_correct_false": r"correct[=:]\s*False",
    "no_results": r"NO RESULTS:",
    "gen0_eval": r"Evaluating initial program|Initial program|generation 0|Gen: 0",
    "db_add": r"Program [0-9a-f-]+ added to DB",
    "embed_401": r"Error getting embedding: Error code: 401",
    "embed_err_any": r"Error getting embedding",
    "new_best": r"New best program:",
    "archive_add": r"added to archive|replaced .* in archive",
    "migration_count": r"Migrated (\d+) programs",
    "meta_rec": r"Meta recommendation|meta_rec",
    "eval_stdout": r"Standard Output|combined_score",
}

totals = Counter()
for r in runs:
    log_txt = (r / "evolution_run.log").read_text(errors="replace")
    c = {k: len(re.findall(v, log_txt)) for k, v in pats.items() if k != "migration_count"}
    migs = [int(x) for x in re.findall(pats["migration_count"], log_txt)]
    c["migrated_total"] = sum(migs)
    # Also check initial program correctness line
    init_lines = [line for line in log_txt.splitlines() if "initial" in line.lower() and ("correct" in line.lower() or "score" in line.lower() or "valid" in line.lower())][:3]
    for k, v in c.items():
        totals[k] += v
    print(f"  {r.name[:48]:48s} | db_add={c['db_add']:3d} valid_F={c['valid_correct_false']:3d} valid_T={c['valid_correct_true']:2d} any_T={c['any_correct_true']:2d} any_F={c['any_correct_false']:3d} no_res={c['no_results']:2d} rnd={c['random_incorrect']:3d} fix={c['fix_mode_attempt']:3d} emb401={c['embed_401']:3d} best={c['new_best']} arch={c['archive_add']} mig={c['migrated_total']}")

print("\nTOTALS across all 18 runs:")
for k, v in sorted(totals.items()):
    print(f"  {k:25s}: {v}")

# Inspect how generation 0 is logged in first run
print("\n=== Sample lines from first run log (gen 0 & first 2 evals) ===")
first_log = (runs[0] / "evolution_run.log").read_text(errors="replace").splitlines()
for i, line in enumerate(first_log[:120]):
    if any(w in line for w in ["correct", "VALID", "DB ADD", "added to DB", "Randomly", "FIX MODE", "initial", "Initial", "gen 0", "Gen: 0", "Embedding", "embedding", "copy", "Copy"]):
        print(f"  L{i+1}: {line[:160]}")
