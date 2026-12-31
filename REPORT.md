# Lottery or Learning? Record-Based Tests for AI Search Logs

*Not peer reviewed.*

**Authors:** s-oogway, with Claude Code (analysis and code) and Gemini Neon (audit and writing)

## Abstract

Agents searching for better code, prompts, or models are usually judged by their best-so-far curve (the highest score seen up to each try). That curve rises even without learning, because more tries give more chances. Using only score logs, we apply two record-based tests to more than 200 public runs from EvoTrace, FrugalEvo, and autoresearch. Under the pre-registered lottery test, 80 autoresearch logs set 3.16 times as many new bests as independent draws, and 111 EvoTrace runs set 1.48 times as many (1.32 to 1.97 across three systems). The fourth EvoTrace system, ShinkaEvolve (ratio 0.96), looked like a lottery because SkyDiscover's bridge never writes `correct.json`, disabling score-based selection across all 18 runs (reported at https://github.com/skydiscover-ai/skydiscover/issues/116). A 20-seed no-LLM test confirms that adding `correct.json` raises the per-seed ratio in 19 of 20 seeds (p < .001) and reaches a higher best score in 20 of 20 seeds. An exploratory drift test shows late EvoTrace progress on math runs (p < .001) but not on ALE-Bench coding contests (p = .99). A pass is not proof of learning.

## Introduction

AI search agents iteratively generate and evaluate candidate code, prompts, or models. Progress is usually reported as a best-so-far curve tracking the best score up to each try. Because more tries always give more chances to get lucky, that curve rises even when an agent learns nothing from past results and simply draws lottery tickets.

How much of a rising best-so-far curve reflects an agent building on what it finds, and how much comes from drawing more tickets? Using only the ordered score log, we apply two statistical tests to more than 200 public runs from EvoTrace, FrugalEvo, and autoresearch across five systems: [SkyDiscover](https://github.com/skydiscover-ai/skydiscover) (including EvoX), [ShinkaEvolve](https://github.com/SakanaAI/ShinkaEvolve) by Sakana AI, [OpenEvolve](https://github.com/algorithmicsuperintelligence/openevolve), [GEPA](https://github.com/gepa-ai/gepa), and [autoresearch](https://github.com/karpathy/autoresearch) by Andrej Karpathy.

Most public runs do more than draw tickets. ShinkaEvolve inside EvoTrace did not. The test singled it out before we opened its raw logs, revealing an integration bug in SkyDiscover's evaluator bridge still present on SkyDiscover's main branch on 27 Dec 2026 (commit `3fa5da1`), reported at https://github.com/skydiscover-ai/skydiscover/issues/116.

## Methods

### Pre-registration and Exploratory Scope

We committed a [pre-registration](notes/02%20Preregistration.md) before computing any record statistic on real data, inspecting only row counts, distinct-value counts, field names, and seed or migration structure. A *pre-registered* analysis specifies tests and predictions in advance; everything added after seeing the main results is *exploratory*.

All p-values are one-sided (testing one direction only) and uncorrected for multiple comparisons, except for two-sided checks (testing either direction) on H2, H4 and the controlled causal test. Before running on real data, we verified that our primary test had *size* (null false-positive rate) <= 5% and *power* (detection rate on a plain hill-climber at N = 100 tries) >= 50%, achieving size <= 4.7% and power >= 98%.

### Data and Inclusion Rules

We pre-registered analyses on two log collections:

- **D1 EvoTrace:** Public runs from [EvoTrace](https://huggingface.co/datasets/ZIB-IOL/EvoTrace) (CC BY 4.0), published in [*What Do Evolutionary Coding Agents Evolve?*](https://arxiv.org/abs/2605.20086) by Pelleriti et al. Each draw is a row with a numeric `combined_score`, excluding seed programs (`iteration_found == 0`) and `migrant` rows, ordered by `iteration_found` then file order. Both accepted and rejected GEPA rows count.
- **D2 autoresearch in the wild:** Public `results.tsv` files with a `val_bpb` column from GitHub code search. Since lower `val_bpb` is better, signs are flipped. The first row (baseline) is dropped, crashes or non-positive values receive the worst possible score, and logs sharing their first 5 scores with an already included log are dropped as copies. D2 was not opened until D1 results were committed, and code was frozen except for file parsing.

Runs require >= 20 draws and >= 5 distinct scores, listing one row per evaluation in order including failed and discarded attempts (omitting failures fakes learning). Pre-registered analyses use all 111 EvoTrace runs and all 80 autoresearch logs with failures counted as the worst scores, before removing any doubtful log. As an exploratory positive control, we also tested 57 public ShinkaEvolve logs from [FrugalEvo](https://github.com/chchenhui/frugalevo).

### The Lottery Test (Pre-registered)

A *record* (or *new best*) occurs when a try beats every earlier try. Under the *lottery null*, tries are independent and scores are *exchangeable* (every ordering is equally likely). For any score distribution, including ties, total records follow an exact *Poisson-binomial distribution* (a sum of independent yes/no outcomes whose probabilities vary by step).

Without ties, a lottery yields about 5 new bests in 100 tries (counting the first). After n tries, the chance of a new best in the next m tries is m/(n+m), so doubling the budget is a 50% coin flip, and the current *dry spell* (tries since the last new best) carries no information about future new bests.

We pre-registered five hypotheses on D1 and D2:

- **H1 (primary):** Per-run exact test for too many records (p < .05) and pooled observed-to-expected ratio (predicted: 30-60% reject; ratio > 1.3).
- **H2 (primary):** Split draws at n = floor(N/2) and test whether the second half strictly beats the first against the tie-exact lottery probability, two-sided (predicted: above lottery rate).
- **H3:** Count records inside the second half alone as a fresh run (predicted: ratio lower than first half and near 1).
- **H4:** At n = floor(N/2), use a *permutation test* (shuffling labels across runs) to test whether a long dry spell (>= median of d/n) lowers the chance of a second-half new best (predicted: yes, because runs differ).
- **H5:** Forecast a second-half new best from the first half, comparing a fitted rate parameter theta against a coin flip by mean *log loss* (probabilistic forecast error) and a *bootstrap* (resampling runs with replacement) (predicted: theta wins).

Pre-registered sensitivity checks were dropping failures, including the seed, and splitting by backend, problem type, and model.

### The Drift Test (Exploratory)

Beating the lottery test is not proof of learning. Starting each try from a random earlier try makes scores wander rather than stay independent, creating extra new bests. When moving up and down are equally likely, however, wandering creates *new worsts* (tries worse than all earlier tries) just as often.

Developed after the main results, the *drift test* compares new bests against new worsts across five or more runs using a *sign-flip test* (flipping each run's difference sign to form a null distribution). Sign-flip p-values use exact enumeration for 16 runs or fewer and 100,000 random sign flips above that. Ties with the current best count as a fraction (ties split). Table 1 shows how often each test fires on simulated searches.

| Simulated search | Lottery test fires (1 run) | Drift test fires (20 runs) |
|---|---|---|
| Independent draws | 4% | 5% |
| Independent draws, many ties | 2% | 4% |
| Builds on a random earlier try | 27% | 4% |
| Builds on the last try | 56% | 4% |
| Builds on the best try | 100% | 100% |
| **Known failure:** random earlier try, starting at a hard lower limit | 35% | 99% |

### Controlled Causal Test Plan

After the lottery test flagged ShinkaEvolve in EvoTrace, we wrote a causal test plan (at 14:45, after only a 1-seed, 20-generation smoke test) to isolate the missing `correct.json` file. We ran real ShinkaEvolve (commit `642664d`) with SkyDiscover's evaluator bridge across 20 seeds and 2 arms on a toy task of 10 numbers with `score = 10 - squared distance to 1` (maximum score 10). The plan specified 100 generations, but runs stalled near the end, so both arms were stopped at 90 evaluations; this change was logged before any result was looked at. No language model (LLM) was used; both arms shared the same *stub mutator* (a random-change generator) and identical settings, differing only in whether `correct.json` was written. The primary test was a two-sided sign-flip test on per-seed ratio differences (patched minus as shipped). Predictions were an as-shipped ratio near 1 with few rejections, a patched ratio > 1.5 with most rejecting, and a higher final best score with the patch; matching arms would refute the causal claim.

## Results

![New bests and new worsts per system, relative to a lottery](results/figure.png)

### Pre-registered Results: Lottery Test and Hypotheses

Table 2 reports the five pre-registered hypotheses on all runs with failures counted as the worst scores, before removing any doubtful log. In the pre-registered sensitivity check splitting EvoTrace by system, GEPA had a ratio of 1.97, OpenEvolve 1.47, EvoX 1.32, and ShinkaEvolve 0.96 with 0 of 17 rejecting. The EvoTrace forecast is rough: runs assigned a 32% chance of setting a later new best actually set one 65% of the time (17 runs).

| Hypothesis | Prediction | EvoTrace (111 runs) | Autoresearch (80 logs) | Outcome |
|---|---|---|---|---|
| H1 | 30-60% of runs reject, pooled ratio > 1.3 | 34 of 111 reject (31%), 760 new bests against 514.8 expected, ratio 1.48 | 62 of 80 reject (78%), 1,272 against 402.5, ratio 3.16 | Held on EvoTrace; on autoresearch the effect was larger than the predicted range |
| H2 | Second half beats first more often than a lottery | 74 runs against 48.4 expected | 67 against 39.5 | Held on both |
| H3 | Second-half ratio lower than first-half and near 1 | 1.36 first half, 1.09 second half | 2.44 and 1.75 | Held on EvoTrace; on autoresearch lower but not near 1 |
| H4 | A long dry spell lowers the chance of a later new best | 61% after a long dry spell, 73% after a short one, p = .22 | 67.5% and 100%, p < .001 | Not supported on EvoTrace; held on autoresearch |
| H5 | Fitted rate forecasts better than a coin flip (gain in log loss above 0) | Gain 0.04, 95% interval -0.03 to 0.11 | Gain 0.32, 95% interval 0.17 to 0.44 | Not supported on EvoTrace; held on autoresearch |

### The ShinkaEvolve Bridge Defect and Controlled Causal Test

The fourth EvoTrace system, ShinkaEvolve, looked like a lottery. One of its 18 runs had too few distinct scores to test, so the figure shows 17 runs. The lottery test singled it out before we opened its raw logs.

Inspecting the logs and code revealed the cause: SkyDiscover's bridge to ShinkaEvolve never writes `correct.json`. Without it, ShinkaEvolve marks every program as incorrect, picks what to change at random, omits the score field from the prompt, and asks the model to fix a bug on every try. All 18 EvoTrace ShinkaEvolve runs ran this way, all using `deepseek-reasoner`. The exact ShinkaEvolve commit used by EvoTrace is unknown, though its log messages match a commit from 24 Feb 2026.

Consistent with selection being off, those 17 testable EvoTrace runs show no excess of new bests over new worsts (71 new bests and 68 new worsts; with ties split, bests are 0.4 behind; p = .52). EvoTrace's ShinkaEvolve results thus reflect ShinkaEvolve without score-based selection and should not be compared with other systems. The other three EvoTrace systems do not use this bridge.

In the 20-seed no-LLM controlled test (stopped at 90 evaluations in both arms after stalling near the end), adding `correct.json` changed behaviour sharply (Table 3). On the primary test, the per-seed ratio was higher with `correct.json` in 19 of 20 seeds, mean difference 1.13 (two-sided sign-flip p < .001). Adding `correct.json` reached a higher best score in 20 of 20 seeds, though the as-shipped ratio of 1.18 was above the predicted "near 1".

| | Programs marked correct | New bests vs a lottery | Runs that beat the lottery test | Median best score (max 10) |
|---|---|---|---|---|
| As shipped | 0 of 1,800 | 1.18 | 2 of 20 | 2.4 |
| With `correct.json` | 1,800 of 1,800 | 2.31 | 19 of 20 | 5.1 |

### Exploratory Results: Drift Test, Filtering, and Positive Control

The drift test, second-half analysis, task split, EvoX drift checks, autoresearch filtering, and FrugalEvo positive control were exploratory and followed the main results. An earlier version failed an [audit by Gemini Neon](audit/) by mishandling ties in the drift test and wrongly stating all EvoTrace progress stops halfway.

With ties split, late EvoTrace progress depends on the task. In the second half of each run (about 44 successful tries, where each half's first try counts as both a new best and a new worst), the 47 math runs still improved (247 new bests versus 201 new worsts, p < .001), whereas the 40 ALE-Bench coding contest runs did not (141 versus 189, p = .99). Under the drift test, EvoX is the weak case (p = .017), and its effect disappears after dropping the first quarter of each run.

On [autoresearch](https://github.com/karpathy/autoresearch), 79 usable logs came from 31 GitHub accounts. Removing 28 doubtful logs (7 appearing to list only kept experiments and 26 with sudden jumps that could reflect a changed setup, 5 overlapping) leaves 51 logs, which set 3.0 times as many new bests as independent draws. Counting each remaining GitHub account once in the drift test gives the same conclusion (22 accounts, p = .001).

As a positive control, we tested [FrugalEvo](https://github.com/chchenhui/frugalevo) logs, where ShinkaEvolve runs without this bridge and selection works. Prediction, committed before computing it: ratio above 1.3. Result: ratio 1.52, with 18 of 57 runs rejecting. After dropping failed programs, the 46 remaining runs show 278 new bests and 136 new worsts (p < .001).

## Limitations

**A pass is not proof of learning.** The drift test assumes that without selection a score is equally likely to rise or fall. If runs start at a hard lower floor, or random changes tend to raise scores, the drift test fires without selection (99% in Table 1's last row). An easier evaluator or faster hardware mid-run gives the same signal. One reassuring check is that the 17 testable ShinkaEvolve runs with selection off on EvoTrace show no excess of new bests (71 and 68; bests 0.4 behind with ties split; p = .52).

**Nearly constant or pass/fail scores break calibration.** When 90% or more of scores sit at the minimum, the drift test rejects a pure lottery up to about 14% of the time instead of 5%. No analysed log approaches that threshold, and the tool warns when this occurs.

**Incomplete logs fake learning.** Dropping failed or discarded attempts inflates record counts. Our tool warns when a log looks filtered, and GitHub autoresearch logs are uneven: exploratory filtering removed 7 kept-only logs and 26 with sudden jumps (5 overlapping), reducing 79 usable logs from 31 accounts to 51, though the drift-test result still holds counting each of the 22 remaining accounts once (p = .001).

**Low power on single short runs and rough forecasts.** With 100 tries, only strong learners are detected 80% of the time. Two pre-registered hypotheses (dry spells and forecasting) were not supported on EvoTrace, where the forecast was poorly calibrated (32% predicted versus 65% observed across 17 runs). P-values are uncorrected for multiple comparisons and one-sided except for H2, H4 and the controlled causal test, and the drift test, second-half analysis, task split, autoresearch filtering, and FrugalEvo check were exploratory.

**Flat late trends are not necessarily useless.** A search reaching a good score early and maintaining it shows no late upward trend, just like a stalled search.

**Scope of the causal test and EvoTrace bug.** The controlled test isolates selection on a toy task where the stub mutator ignores the prompt, so the gap size depends on the stub and only the direction transfers to real LLM runs. In real runs, prompts also changed, and we cannot separate each part's contribution. The test also ran an earlier patch version making the same decision on every program in that test. All 18 affected EvoTrace runs used `deepseek-reasoner`, one had too few distinct scores to test, and EvoTrace's exact ShinkaEvolve commit is unknown (log messages match 24 Feb 2026).

**Prior-art search is not exhaustive.** We searched for earlier uses of these tests on AI-agent logs and earlier reports of the SkyDiscover bug, finding none. That is not proof none exist.

## Related Work

The underlying statistics are not new. Rényi derived how often records occur. Foster and Stuart (1954) tested for trends by comparing upper and lower records. [Myers and Wilf (2007)](https://arxiv.org/abs/math/0701078) analysed records when values repeat. [RecordTest](https://doi.org/10.18637/jss.v106.i05) by Castillo-Mateo, Cebrián, and Asín is a mature R package for record-based trend tests. The rate model behind the forecast comes from Ewens (1972) and Nevzorov. As far as we could find, applying these tests to AI search logs and the resulting findings are new.

Our study builds on public logs and evaluations of evolutionary and iterative coding agents, including Pelleriti et al., [*What Do Evolutionary Coding Agents Evolve?*](https://arxiv.org/abs/2605.20086); Zheng et al., [*Long-Horizon Scaling*](https://arxiv.org/abs/2609.35236); Zhang et al., [*What Makes an LLM a Good Optimizer?*](https://arxiv.org/abs/2604.19440); Oved et al., [*Evolution or Illusion?*](https://arxiv.org/abs/2609.19799); and Gideoni et al., [*Simple Baselines are Competitive with Code Evolution*](https://arxiv.org/abs/2602.16805).

## Data and Code Availability

All repository code is released under the MIT license. The datasets are [EvoTrace](https://huggingface.co/datasets/ZIB-IOL/EvoTrace) (CC BY 4.0), [FrugalEvo](https://github.com/chchenhui/frugalevo) logs, and public `results.tsv` files listed in [`data/`](data/). The pre-registration is in [`notes/02 Preregistration.md`](notes/02%20Preregistration.md), the lab notebook (including wrong turns, opening as an Obsidian vault) is in [`notes/`](notes/), the audit is in [`audit/`](audit/), and the SkyDiscover patch and no-LLM reproduction are in [`upstream/`](upstream/). The bug is reported at https://github.com/skydiscover-ai/skydiscover/issues/116.

To install and run the tool on your own logs (dropping the first row as baseline unless `--keep-first` is passed):

```bash
pip install -e .
```

```bash
lottery-or-learning run1.tsv run2.tsv run3.tsv run4.tsv run5.tsv --column val_bpb --minimize --fail-at-or-below 0
```

From Python, call `lottery_test(scores)` for one run or `drift_test(list_of_runs)` for several runs. To reproduce the analyses, run `python tests/test_core.py`, followed by the numbered scripts in [`analysis/`](analysis/). Scripts 01, 03, 06 and 08 to 12 run from `data/` (with script 10 run last); the remaining scripts download public logs.
