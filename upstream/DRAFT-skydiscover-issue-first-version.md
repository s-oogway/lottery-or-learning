> Draft. Not posted.

**Title:** ShinkaEvolve backend never writes `correct.json`, so every program is treated as incorrect

The evaluator wrapper in `skydiscover/optimize/extras/external/shinkaevolve_backend.py` (3fa5da1) writes `metrics.json` but not `correct.json`. ShinkaEvolve defaults to `correct=False` when that file is missing (`shinka/utils/general.py`), so every program, valid or not, is stored as incorrect.

With ShinkaEvolve 642664d (24 Feb 2026) this means:
- parents are drawn uniformly from all stored programs (`shinka/database/dbase.py`, "No correct programs. Randomly sampled incorrect program");
- every prompt is a FIX prompt, which leaves out the score;
- the archive, elites and migration stay inactive.

Runs still finish and report a best score, because the backend falls back to the highest-scoring program when `get_best_program()` returns nothing (lines 283-286). So nothing looks wrong. The logs show it: `grep -c "Randomly sampled incorrect" evolution_run.log`.

**Effect:** in 20 paired seeds on a toy task with a stub in place of the LLM, 0 of 1,800 programs were marked correct as shipped and 1,800 of 1,800 with the file written. The best score was higher in all 20 seeds. The stub ignores the prompt, so this tests selection only.

**Fix:** the attached patch writes `correct.json`. A program counts as correct if there is no `error`, `combined_score` is a finite number, and `validity` is absent or above 0. One choice for you: ALE-Bench evaluators can report a `judge_result` other than ACCEPTED without setting `error` or `validity`, and those programs would still count as correct.

Two related notes. With recent ShinkaEvolve versions the backend fails earlier, because `AsyncEvolutionRunner` no longer exists there. And earlier results from this backend may be worth rechecking with the grep above; I have not checked any beyond the public EvoTrace logs.
