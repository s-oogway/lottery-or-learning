Fixes #116

### What changed and why

The evaluator wrapper `shinkaevolve_backend.py` appends writes `metrics.json` but not `correct.json`. ShinkaEvolve treats missing `correct.json` as `correct=False`, so every program is stored as incorrect, parents are sampled at random, and score-based selection never runs.

The wrapper now also writes `correct.json` (correct with no `error`, `combined_score` a finite number, and `validity` absent, `None`, or above 0). Same patch as the issue, plus new test `tests/extras/external/test_shinkaevolve_bridge.py`, which replaces `shinka` with a stub, calls the real `run()`, executes the produced wrapper, and checks `correct.json` for 7 evaluator results (all 7 fail without the fix, pass with it).

### Checks

- macOS: `black` and `isort` clean; `mypy` clean with `--platform linux`.
- `pytest tests/ -m "not slow and not integration"` (Python 3.10, 3.13): 796 passed, 6 failed. Same number fail on `main` without this change (6 failed, 789 passed): SkyOpt hook and keepalive tests.
- ShinkaEvolve's `load_results()` (commit `c0eeef7`): valid program loads as `correct=True` with the fix, `correct=False` without.

### Notes

- **Behaviour change:** ShinkaEvolve runs through this backend now select parents by score, so results will differ from earlier runs.
- **Not tested with a real LLM:** The issue's controlled test used a stub instead of the LLM.
- **Not covered:** Evaluators with their own `__main__` block skip this wrapper, before and after.
- **Not covered:** ALE-Bench evaluators can report a `judge_result` other than `ACCEPTED` without setting `error` or `validity`; those count as correct. Happy to add a check if you want it.

AI disclosure: written with Claude Code; description by Gemini Neon.
