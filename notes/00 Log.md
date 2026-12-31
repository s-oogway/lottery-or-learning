# Log
Append-only. Times are local (PST), 31 Dec 2026. Deadline 20:58.

- 14:18 Goal set. Read *Breaking past the limits of iteration* in full.
- 14:20 Wrote candidates below **before** any literature search (notes: generate before showing known solutions).

See [[01 Candidates]].
- 14:22 Prior-art pass 1. C dropped: covered by several Nov-Dec 2026 papers (arXiv 2611.12137, 2611.31216). B open but parked. A: no application of record theory / exchangeability null to AI-agent search logs found in web search, Lacuna or OpenAlex. "Not found" is not "does not exist".
  - Nearest: Long-Horizon Scaling (2609.35236) measures dry spells with within-cell regressions, no i.i.d. null. LLM optimizer trajectory analysis (2604.19440) correlates "breakthrough rate" with final score, no null.
  - Data: EvoTrace (2605.20086), 121 public runs, CC BY 4.0.
- 14:24 Kill-test for A passed on synthetic data (`results/power.json`). Found structural traps in EvoTrace: 365 migrant copies, duplicated seeds. Found 100+ public autoresearch logs for a second dataset.
- Pre-registration committed. See [[02 Preregistration]].
- 14:25 D1 (EvoTrace) run exactly as pre-registered: 34/111 runs reject the lottery; pooled records/expected 1.48; second-half win 74 vs 48.4 expected; ratio inside second half 1.09. H4 not significant (p=.22). H5 gain CI crosses 0. Not yet checked for artifacts. D2 not opened yet.
- 14:30 Checked the odd backend (ShinkaEvolve, 0/17 reject, ratio 0.96). Raw logs show all 18 runs had **selection switched off**: every program marked incorrect, parents sampled at random, every proposal in FIX mode, embeddings failing auth. The lottery test had flagged this backend blind. No existing report found on HF or GitHub.
- 14:31 **Root cause found and reproduced.** SkyDiscover's ShinkaEvolve bridge writes metrics.json but never correct.json; ShinkaEvolve defaults to correct=False; so it samples parents at random. All 18 evaluate.py files in EvoTrace have the defect, and it is still in SkyDiscover main (3fa5da1, 27 Dec 2026). Patch + repro in `upstream/`. Paper (arXiv HTML v1) does not mention it. Nothing posted publicly yet: needs the owner's OK.
- 14:31 Opening D2 now, test code frozen.
- 14:32 D2 run with frozen tests: 80 logs, 62 reject (78%), ratio 3.16, second half 1.75, H4 p=1e-4, H5 gain 0.32 [0.17, 0.44]. Suspicious: some logs list only kept experiments (31 records in 32 rows), which fakes learning; owners contribute many logs each. Stress-testing (exploratory from here).
- 14:34 Robustness: D2 holds after dropping censored logs (76%) and with one random log per owner (69%, 30 owners). Shinka vs other backends on same problem+model: ratio gap 0.56, p=.005. A single 100-eval run only has 80% power when theta >= 2.9, so "not rejected" is not "proved lottery".
- 14:34 Starting causal test: real ShinkaEvolve, stub mutator instead of an LLM (free), with vs without correct.json.
- 14:45 Causal test: smoke test works (as shipped 19/19 random parents; patched 0). Plan and predictions committed, 40 runs started.
- 14:47 Checked an independent project (chchenhui/frugalevo) suspecting the same bug. **Suspicion wrong**: its ShinkaEvolve runs are healthy (programs accepted, almost no random parents). Using it as a positive control instead. Prediction before computing: ratio > 1.3.
- 14:48 Deviation in causal test: runs stall at ~95/100 on lost async jobs, so both arms stop at 90 evaluations. Changed before any result was looked at; partial outputs deleted.
- 14:49 Positive-control prediction **held**: 57 healthy ShinkaEvolve runs from frugalevo have ratio 1.52 (18/57 reject), against 0.96 (0/17) for the broken EvoTrace ones. Different tasks and models, so this is supporting evidence, not a clean comparison.
- 14:49 Built the command-line tool, 7/7 tests pass. Checked its forecast on real runs (exploratory): **weak at the low end**. EvoTrace runs forecast at 32% on average actually improved 65% of the time (n=17). The tool now calls that number rough.
- 14:53 **Independent review found a hole.** Maths, bug and recomputed numbers hold. But children that inherit a random parent's score plus symmetric noise, *with no selection*, reject the lottery ~30% of the time at ratio 1.43, almost the EvoTrace headline (31%, 1.48). So "rejects the lottery" is not "is learning". Also: every ShinkaEvolve prompt was a bug-fix prompt, so 0.96 can't be pinned on parent selection alone.
- 14:53 Plan for a second null, written before computing it on any data: under direction-neutral drift, new bests and new worsts are equally likely, so flip the sign of (bests - worsts) per run. Failures dropped (they are floor scores). Prediction: EvoTrace working backends and autoresearch show an excess of bests; broken ShinkaEvolve does not. If working backends don't, the EvoTrace claim falls to "not a lottery, maybe just drift".
- 14:56 **Drift null: claim survives.** On simulations it false-alarms 3-6% on unselected drift (lottery test: 27-57%) and 6.7% on a pure lottery with 20 runs, and always catches selection. Real logs (bests ratio / worsts ratio / p): autoresearch 3.18/0.76/<.001; GEPA 1.98/0.78/<.001; FrugalEvo Shinka 1.54/0.77/<.001; OpenEvolve 1.45/0.83/<.001; EvoX 1.33/1.03/.046 (weak); broken Shinka 0.94/0.96/.43.
- 14:56 **Causal test done** (20 seeds x 2 arms, 90 evaluations each). As shipped: 0/1800 programs accepted, ratio 1.18, 2/20 reject. With correct.json: 1800/1800 accepted, ratio 2.31, 19/20 reject, final best higher in 20/20 seeds. Primary p = 1e-5. Predictions held, except "near 1" was 1.18 (p=.018), which is what unselected drift looks like.
- 14:57 Stress test: drift result survives dropping the first 25% (3 working EvoTrace backends p=.0003; EvoX alone does not, p=.68) and dropping level-shift logs. **New, exploratory:** in the second half those backends show no direction (388 bests, 390 worsts, p=.54); autoresearch still does (539 vs 291).
- 14:57 Wrote README, Findings, tool, upstream drafts. Nothing posted outside the private repo. See [[Findings]].
- 14:58 Clean-clone check failed on the figure: causal values had been added by hand. Moved into script 11.
- 14:59 Fresh clone from GitHub: tests pass, all offline scripts rerun with identical outputs (see commit).
- 15:05 Owner asked for an outside audit by Gemini Neon (Antigravity), and if it passes, for Neon to write the official documents. Brief and pass rule committed before the audit: `audit/BRIEF.md`.
- 15:20 **Neon audit 1: FAIL.** Verbatim in `audit/NEON-AUDIT-1.md`, its scripts in `audit/neon-scripts-1/`. Worst: the drift test mishandles ties; the second-half EvoTrace claim pools two opposite effects; the patch would accept NaN scores. Bug, 18 runs and all numbers confirmed. Checking each point before changing anything.
