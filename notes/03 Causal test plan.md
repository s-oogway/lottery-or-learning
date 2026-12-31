# Causal test plan (written 14:45, after a 1-seed 20-generation smoke test only)
Real ShinkaEvolve (642664d) + SkyDiscover's evaluator bridge. Same stub mutator and settings in both arms. The only difference is whether correct.json is written.
- 20 seeds x 2 arms x 100 generations. Toy task: 10 numbers, score = 10 - squared distance to 1. No LLM.
- **Primary:** per-seed difference in records/expected (patched minus as shipped), sign-flip test.
- **Predictions:** as shipped ratio near 1, few rejections; patched ratio > 1.5, most reject; patched final best is higher.
- **Would refute the causal claim:** both arms look alike.
- Limit: the size of the gap depends on the stub, so only the direction transfers to real LLM runs.
