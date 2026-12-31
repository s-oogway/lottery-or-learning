### Summary

The evaluator wrapper in `skydiscover/optimize/extras/external/shinkaevolve_backend.py` (`3fa5da1`) writes `metrics.json` but not `correct.json`. Because ShinkaEvolve defaults to `correct=False` when that file is missing (`shinka/utils/general.py`), every program, valid or not, is stored as incorrect.

### Impact

With ShinkaEvolve `642664d` (24 Feb 2026), this means:
- Parents are drawn uniformly from all stored programs (`shinka/database/dbase.py`, `"No correct programs. Randomly sampled incorrect program"`).
- Every prompt is a FIX prompt, which leaves out the score.
- The archive, elites, and migration stay inactive.

Runs still finish and report a best score because the backend falls back to the highest-scoring program when `get_best_program()` returns nothing (lines 283-286), so nothing looks wrong. You can see this in the logs:

```bash
grep -c "Randomly sampled incorrect" evolution_run.log
```

### Observed Effect

In 20 paired seeds on a toy task with a stub in place of the LLM:
- **As shipped:** 0 of 1,800 programs were marked correct.
- **With `correct.json` written:** 1,800 of 1,800 programs were marked correct, and the best score was higher in all 20 seeds.

The stub ignores the prompt, so this tests selection only.

### Proposed Fix

The patch below writes `correct.json`. A program counts as correct if there is no `error`, `combined_score` is a finite number, and `validity` is absent or above 0:

```diff
diff --git a/skydiscover/optimize/extras/external/shinkaevolve_backend.py b/skydiscover/optimize/extras/external/shinkaevolve_backend.py
index 64454c9..1be833c 100644
--- a/skydiscover/optimize/extras/external/shinkaevolve_backend.py
+++ b/skydiscover/optimize/extras/external/shinkaevolve_backend.py
@@ -185,14 +185,16 @@ async def run(
 
     # ShinkaEvolve runs the evaluator as a CLI subprocess:
     #   python evaluate.py --program_path X --results_dir Y
-    # and expects results written to results_dir/metrics.json.
+    # and expects results_dir/metrics.json plus results_dir/correct.json. Without
+    # correct.json every program counts as incorrect, which disables score-based
+    # parent selection (parents are then sampled at random in "fix" mode).
     # SkyDiscover evaluators are just a function: evaluate(path) -> dict.
     # Bridge the gap by appending a CLI wrapper.
     if "__main__" not in eval_str:
         eval_str += """
 
 if __name__ == "__main__":
-    import argparse, json, os
+    import argparse, json, math, os
     parser = argparse.ArgumentParser()
     parser.add_argument("--program_path", required=True)
     parser.add_argument("--results_dir", required=True)
@@ -201,6 +203,17 @@ if __name__ == "__main__":
     result = evaluate(args.program_path)
     with open(os.path.join(args.results_dir, "metrics.json"), "w") as f:
         json.dump(result, f)
+    error = result.get("error")
+    score = result.get("combined_score")
+    validity = result.get("validity")
+    correct = (
+        not error
+        and isinstance(score, (int, float))
+        and math.isfinite(score)
+        and (validity is None or validity > 0)
+    )
+    with open(os.path.join(args.results_dir, "correct.json"), "w") as f:
+        json.dump({"correct": bool(correct), "error": str(error) if error else None}, f)
 """
 
     runner = AsyncEvolutionRunner(
```

**One choice for you:** ALE-Bench evaluators can report a `judge_result` other than `ACCEPTED` without setting `error` or `validity`, and those programs would still count as correct.

### Related Notes

- With recent ShinkaEvolve versions, the backend fails earlier because `AsyncEvolutionRunner` no longer exists there.
- Earlier results from this backend may be worth rechecking with the `grep` above; I have not checked any beyond the public EvoTrace logs.

Found with help from Claude Code; the code trace was independently checked by Gemini Neon.
