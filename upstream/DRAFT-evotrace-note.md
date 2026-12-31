> Draft. Not posted.

**Title:** The 18 ShinkaEvolve runs were made with score-based selection disabled (upstream bridge bug)

Thank you for publishing the full logs; this could not have been found without them.

In all 18 `shinkaevolve/` runs, every program is stored with `correct=False`. The SkyDiscover evaluator wrapper in each run's `evaluate.py` writes `metrics.json` but not `correct.json`, and ShinkaEvolve treats a missing file as incorrect. As a result parents were drawn at random (about 99 "Randomly sampled incorrect program" lines per run) and every prompt was a bug-fix prompt that leaves out the score field (one evaluator, `circle_packing`, also prints its score to stdout, which the prompt does include). Embedding calls also failed with 401 errors, so novelty filtering was probably inactive too.

The bug is in the bridge, not in your analysis, and the other three backends do not use this bridge. Comparisons that include ShinkaEvolve probably need a caveat or a rerun. Did you notice this already? If so, a line in the dataset card would help others.

Per-run counts, a reproduction and a patch: [link]
