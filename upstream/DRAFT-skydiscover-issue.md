> Draft. Not posted.

**Title:** ShinkaEvolve backend never writes `correct.json`, so every program is treated as incorrect

The evaluator wrapper in `skydiscover/optimize/extras/external/shinkaevolve_backend.py` (3fa5da1) writes `metrics.json` but not `correct.json`. ShinkaEvolve defaults to `correct=False` when that file is missing (`shinka/utils/general.py`), so every program, valid or not, is stored as incorrect.

With ShinkaEvolve 642664d (24 Feb 2026) this means:
- parents are drawn uniformly from all stored programs (`shinka/database/dbase.py`, "No correct programs. Randomly sampled incorrect program");
- every prompt is a FIX prompt;
- the archive, elites and migration stay inactive.

Runs still finish and report a best score, so nothing looks wrong. The logs show it: `grep -c "Randomly sampled incorrect" evolution_run.log`.

**Effect:** in 20 paired seeds on a toy task with a stub in place of the LLM, 0 of 1,800 programs were accepted as shipped and 1,800 of 1,800 with the file written. The final best was higher in all 20 seeds.

**Fix:** the attached patch writes `correct.json` from the evaluator's `error` and `validity` fields. One gap: ALE-Bench evaluators that report a non-ACCEPTED `judge_result` without setting either field would still count as correct.

Two related notes. With recent ShinkaEvolve versions the backend fails earlier, because `AsyncEvolutionRunner` no longer exists there. And earlier results from this backend may be worth rechecking with the grep above; I have not checked any beyond the public EvoTrace logs.
