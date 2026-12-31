# lottery-or-learning

**Is your AI search agent building on what it finds, or just drawing lottery tickets?**

Agents that search for better code, prompts, or models are usually judged by their best score so far. That curve goes up even if the agent learns nothing, because more tries give more chances.

This repo provides two tests that look for the difference using only the score log. A **new best** is a try that beats every earlier score in a run, and a **new worst** is a try worse than every earlier score. A **lottery** is a sequence of independent tries where every ordering of the scores is equally likely. Below is what these tests showed on more than 200 public runs.

![New bests and new worsts per system, relative to a lottery](results/figure.png)

## What we found

### 1. Most public runs do more than draw tickets

After removing doubtful logs, 51 [autoresearch](https://github.com/karpathy/autoresearch) logs from GitHub set 3.0 times as many new bests as a lottery would. Three of the four systems in the EvoTrace dataset set 1.3 to 2.0 times as many.

EvoX is the weak case (p = .017): its effect disappears once the first quarter of each run is dropped. Here, a **p-value** is the probability of a result at least this extreme if there is no effect; all p-values in this document are one-sided (testing in one direction only) and not corrected for the number of comparisons.

### 2. ShinkaEvolve looked like a lottery, and there was a reason

The fourth EvoTrace system, ShinkaEvolve, connects to SkyDiscover through a bridge that never writes a file called `correct.json`. Without that file, ShinkaEvolve marks every program as incorrect, picks what to change at random, leaves the score field out of the prompt, and asks the model to fix a bug each time.

All 18 ShinkaEvolve runs in EvoTrace ran this way. The test singled this system out before we had opened its raw logs.

### 3. Adding `correct.json` changes the behaviour

We ran the real ShinkaEvolve on a toy task with a random-change generator in place of the large language model (LLM), across 20 seeds, with and without `correct.json`:

| | Programs marked correct | New bests vs a lottery | Runs that beat the lottery test | Median best score (max 10) |
|---|---|---|---|---|
| As shipped | 0 of 1,800 | 1.18 | 2 of 20 | 2.4 |
| With `correct.json` | 1,800 of 1,800 | 2.31 | 19 of 20 | 5.1 |

The version with the file reached a higher best score in 20 of 20 seeds.

**What this means for EvoTrace:** its ShinkaEvolve results describe ShinkaEvolve without score-based selection, so they should not be used to compare it with other systems. The other three systems do not use this bridge. [skydiscover-ai/skydiscover issue 116](https://github.com/skydiscover-ai/skydiscover/issues/116) reports the bug, and the defect was still in SkyDiscover's main branch on 27 Dec 2026 (commit 3fa5da1). A patch and a no-LLM reproduction are in [`upstream/`](upstream/).

### 4. In EvoTrace, late progress depends on the task

In the second half of each run (about 44 successful tries), the 47 math runs were still improving: 247 new bests and 201 new worsts, p < .001 with ties split (counting tied scores as a fraction of a new best or worst). The 40 runs on ALE-Bench coding contests were not: 141 and 189, p = .99. (Each half's first try counts as both.)

## Use it on your own logs

Install the package locally, then pass your score logs to the command-line tool:

```bash
pip install -e .
```
```bash
lottery-or-learning run1.tsv run2.tsv run3.tsv run4.tsv run5.tsv --column val_bpb --minimize --fail-at-or-below 0
```

Each log needs one row per evaluation, in order, with **failed and discarded attempts included**. Leaving them out fakes learning, and the tool warns when a log looks like that. The first row is treated as your **baseline** (initial score) and dropped; pass `--keep-first` to keep it.

From Python, call `lottery_test(scores)` for one run and `drift_test(list_of_runs)` for several.

## How the tests work

All p-values are one-sided and not corrected for the number of comparisons.

**Lottery test (one run).** If tries are independent, every ordering of the scores is equally likely. The number of new bests then follows a known exact distribution, whatever the scores look like, ties included. With no ties, a lottery gives:
- about 5 new bests in 100 tries, counting the first;
- a new best with probability 50% when you double the budget;
- no information from how long you have gone without one.

**Drift test (five or more runs).** Beating the lottery is not proof of learning. If each try starts from a random earlier one, scores wander, and wandering also sets new bests. If going up and going down are equally likely, however, wandering sets new *worsts* just as often. This test asks whether bests outnumber worsts, by flipping signs across runs. A score that ties the current best counts as a fraction of a new best.

The table below shows how often each test fires on simulated searches:

| Simulated search | Lottery test fires (1 run) | Drift test fires (20 runs) |
|---|---|---|
| Independent draws | 4% | 5% |
| Independent draws, many ties | 2% | 4% |
| Builds on a random earlier try | 27% | 4% |
| Builds on the last try | 56% | 4% |
| Builds on the best try | 100% | 100% |
| **Known failure:** random earlier try, starting at a hard lower limit | 35% | 99% |

## Limits

- **A pass is not proof of learning.** The drift test assumes that, without selection, a run is as likely to go up as down. If runs start at a hard floor, or random changes tend to raise the score, it fires with no selection at all (last row above). An evaluator that gets easier, or better hardware mid-run, does the same. One reassuring sign: the ShinkaEvolve runs with selection off, on EvoTrace tasks, show no excess of bests (71 and 68; with ties split, bests are 0.4 behind; p = .52).
- **It does not suit pass/fail or nearly constant scores.** When 90% or more of the scores sit at the minimum, the drift test rejects a pure lottery up to about 14% of the time instead of 5%. No log used here is close to that, and the tool prints a warning.
- **Autoresearch logs are uneven.** The 79 usable logs come from 31 GitHub accounts. We removed 7 that seem to list only kept experiments and 26 with a sudden jump that could be a changed setup (5 are both), leaving 51. Counting each account once, the result holds (22 accounts, p = .001).
- **One short run says little.** With 100 tries, only strong learners are caught 80% of the time.
- **Some analyses came after the main results.** The drift test, the second-half result, and the math/contest split came after the main results. The lottery test and its hypotheses were [pre-registered](notes/02%20Preregistration.md) (recorded in advance). Two of those five hypotheses, about dry spells and forecasting, were not supported on EvoTrace. An [audit by Gemini Neon](audit/) failed an earlier version that mishandled ties in the drift test and wrongly said all EvoTrace progress stops halfway.
- **A run with no upward trend late on is not useless.** A search that has reached a good level and stays there looks the same.
- **The forecast is rough.** EvoTrace runs given a 32% chance of a later new best got one 65% of the time (17 runs).
- **The controlled test covers only selection.** It uses a toy task whose stand-in for the LLM ignores the prompt. In the real runs the prompts also changed, and we cannot say how much each part matters. It was run with an earlier version of the patch, which makes the same decision on every program in that test.
- **All 18 affected runs used one model**, deepseek-reasoner. One of the 18 has too few distinct scores to test, so the figure shows 17. We do not know which ShinkaEvolve commit EvoTrace used; its log messages match one from 24 Feb 2026.
- **Earlier work may exist.** We searched for earlier uses of these tests on AI-agent logs, and for earlier reports of the bug, and found none. That is not proof there are none.

## Credit

**The statistics are not new.** Rényi worked out how often **records** (new bests or new worsts) occur. Foster and Stuart (1954) tested for trends by comparing upper and lower records. [Myers and Wilf (2007)](https://arxiv.org/abs/math/0701078) covered records when values repeat. [RecordTest](https://doi.org/10.18637/jss.v106.i05) by Castillo-Mateo, Cebrián, and Asín is a mature R package for record-based trend tests. The rate model behind the forecast is Ewens's (1972) and Nevzorov's. What is new, as far as we could find, is using such tests on AI search logs, and the results.

**Systems studied:** [SkyDiscover](https://github.com/skydiscover-ai/skydiscover), which includes EvoX; [ShinkaEvolve](https://github.com/SakanaAI/ShinkaEvolve) by Sakana AI; [OpenEvolve](https://github.com/algorithmicsuperintelligence/openevolve); [GEPA](https://github.com/gepa-ai/gepa); and [autoresearch](https://github.com/karpathy/autoresearch) by Andrej Karpathy.

**Data:** [EvoTrace](https://huggingface.co/datasets/ZIB-IOL/EvoTrace) (CC BY 4.0), from [*What Do Evolutionary Coding Agents Evolve?*](https://arxiv.org/abs/2605.20086) by Pelleriti et al.; [FrugalEvo](https://github.com/chchenhui/frugalevo) logs; and public `results.tsv` files named in [`data/`](data/). This work was only possible because these people published full logs.

**Related work:** Zheng et al., [*Long-Horizon Scaling*](https://arxiv.org/abs/2609.35236); Zhang et al., [*What Makes an LLM a Good Optimizer?*](https://arxiv.org/abs/2604.19440); Oved et al., [*Evolution or Illusion?*](https://arxiv.org/abs/2609.19799); Gideoni et al., [*Simple Baselines are Competitive with Code Evolution*](https://arxiv.org/abs/2602.16805).

## Reproduce

Run `python tests/test_core.py`, then the numbered scripts in [`analysis/`](analysis/). Scripts 01, 03, 06, and 08 to 12 run from the files in `data/` (10 last); the others download public logs.

The lab notebook, including wrong turns, is in [`notes/`](notes/) and opens as an Obsidian vault.

The full write-up is in [`REPORT.md`](REPORT.md).

Made by s-oogway with Claude Code; audited and written up by Gemini Neon. MIT license.
