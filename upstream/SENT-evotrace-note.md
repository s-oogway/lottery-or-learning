> Posted 31 Dec 2026: https://huggingface.co/datasets/ZIB-IOL/EvoTrace/discussions/1

Score-based selection was disabled in all 18 ShinkaEvolve runs (upstream bridge bug)

Thank you for publishing the full EvoTrace logs; this could not have been found without them.

In all 18 `shinkaevolve/` runs, every program is stored with `correct=False`. The SkyDiscover bridge (the evaluator wrapper in each run's `evaluate.py`) writes `metrics.json` but not `correct.json`, and ShinkaEvolve treats that missing file as incorrect.

As a result, parent programs were drawn at random (about 99 "Randomly sampled incorrect program" lines per run), and every prompt was a bug-fix prompt that leaves out the score field. One evaluator, `circle_packing`, also prints its score to stdout (standard output), which the prompt does include. Embedding calls also failed with 401 errors, so novelty filtering was probably inactive too.

The bug is in the bridge, not in your analysis, and the other three backends do not use this bridge. Comparisons that include ShinkaEvolve probably need a caveat or a rerun. Did you notice this already? Adding a note in the dataset card would help others.

The public report (including the patch) is here: https://github.com/skydiscover-ai/skydiscover/issues/116

Found with help from Claude Code; checked by Gemini Neon.
