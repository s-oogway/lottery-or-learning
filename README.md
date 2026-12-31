# lottery-or-learning

**Is your AI search agent building on what it finds, or just drawing lottery tickets?**

Agents that search for better code, prompts or models are usually judged by their best score so far. That curve goes up even if the agent learns nothing, because more tries give more chances. This repo has two exact tests that tell the difference from the score log alone, and what they showed on 230+ public runs.

![New bests and new worsts per system, relative to a lottery](results/figure.png)

## What we found

1. **Most public runs do more than draw tickets.** Autoresearch logs on GitHub set 3.2 times as many new bests as a lottery would. Three of the four systems in the EvoTrace dataset set 1.3 to 2.0 times as many. EvoX is the weak case: p = .045, and its effect disappears once the first quarter of each run is dropped.
2. **In EvoTrace the progress comes early.** Looking only at the second half of each run (about 50 tries), the three working systems set 388 new bests and 390 new worsts: no direction left. Autoresearch runs were still climbing, 539 to 291.
3. **The fourth EvoTrace system, ShinkaEvolve, looked exactly like a lottery, and there was a reason.** The bridge that connects it to SkyDiscover never writes a file called `correct.json`. ShinkaEvolve then marks every program as incorrect, picks what to improve at random, and asks the model to fix a bug each time. All 18 ShinkaEvolve runs in EvoTrace ran this way. The test singled this system out before we had opened its raw logs.
4. **Adding that one file changes the behaviour.** We ran the real ShinkaEvolve on a toy task with a random-change generator in place of the LLM: 20 seeds, with and without the file.

| | Programs accepted | New bests vs a lottery | Runs that beat the lottery test | Median final score (max 10) |
|---|---|---|---|---|
| As shipped | 0 of 1,800 | 1.18 | 2 of 20 | 2.4 |
| With `correct.json` | 1,800 of 1,800 | 2.31 | 19 of 20 | 5.1 |

The fixed version ended higher in 20 of 20 seeds.

**What this means for EvoTrace:** its ShinkaEvolve results describe ShinkaEvolve with its feedback cut, so they should not be used to compare it with other systems. The other three systems are not affected by this bug. The defect was still in SkyDiscover's main branch on 27 Dec 2026 (commit 3fa5da1). A patch and a no-LLM reproduction are in [`upstream/`](upstream/).

## Use it on your own logs

```bash
pip install -e .
```
```bash
lottery-or-learning run1.tsv run2.tsv run3.tsv run4.tsv run5.tsv --column val_bpb --minimize --fail-at-or-below 0
```

One row per evaluation, in order, **failed and discarded attempts included**. Leaving them out fakes learning, and the tool warns when a log looks like that. The first row is treated as your baseline and dropped (`--keep-first` to keep it).

From Python: `lottery_test(scores)` for one run, `drift_test(list_of_runs)` for several.

## How the tests work

**Lottery test (one run).** If tries are independent, every ordering of the scores is equally likely. The number of new bests then has a known exact distribution, whatever the scores look like. Three things follow for a lottery (the last two assume no ties at the top):
- about 5 new bests are expected in 100 tries;
- doubling the budget gives a new best with probability 50%;
- how long you have gone without one tells you nothing.

**Drift test (five or more runs).** Beating the lottery is not proof of learning. If each try starts from a random earlier one, scores wander, and wandering also sets new bests: in simulation it beat the lottery test 27% of the time with no selection at all. But wandering sets new *worsts* just as often. So this test asks whether bests outnumber worsts, by exact sign flips across runs.

| Simulated search | Lottery test fires | Drift test fires (20 runs) |
|---|---|---|
| Independent draws | 5% | 7% |
| Builds on a random earlier try | 27% | 3% |
| Builds on the last try | 57% | 6% |
| Builds on the best try | 100% | 100% |

## Limits

- **A pass is not proof of learning.** An evaluator that gets easier, or a hardware upgrade mid-run, also gives more bests than worsts. In 26 autoresearch logs every score after some point beats every score before it, which can come from a changed setup. Without them the result holds: 35 of the other 53 beat the lottery test.
- **One short run says little.** With 100 tries, only strong learners are caught 80% of the time.
- **The second-half result does not say late tries are useless.** It says they were no longer getting better on average. A search that has reached a good level and stays there looks the same.
- **The drift test and the second-half comparison of bests and worsts were added after the main results were known**, because an AI review of this work showed the lottery test alone could not support our first reading. The lottery test and its hypotheses were [pre-registered](notes/02%20Preregistration.md). Two of those five hypotheses, about dry spells and forecasting, were not supported on EvoTrace.
- **The forecast is rough.** EvoTrace runs given a 32% chance of a later new best got one 65% of the time (17 runs).
- **The controlled test shows direction, not size.** It uses a toy task and no LLM. In the real runs three things broke together (random parents, bug-fix prompts, inactive archive), and we cannot say how much each matters.
- **All 18 affected runs used one model**, deepseek-reasoner. One of the 18 has too few distinct scores to test, so the figure shows 17. We do not know which ShinkaEvolve commit EvoTrace used; its log messages match one from 24 Feb 2026.
- We searched for earlier uses of these tests on AI-agent logs, and for earlier reports of the bug, and found none. That is not proof there are none.

## Credit

The statistics are old: Rényi on records, and Foster and Stuart (1954), who tested for trends by counting upper and lower records. What is new here, as far as we could find, is using them on AI search logs, the exact handling of ties, and the results.

Data: [EvoTrace](https://huggingface.co/datasets/ZIB-IOL/EvoTrace) (CC BY 4.0, [paper](https://arxiv.org/abs/2605.20086)), [FrugalEvo](https://github.com/chchenhui/frugalevo) logs, and public `results.tsv` files named in [`data/`](data/). Related work on long agent runs: [2609.35236](https://arxiv.org/abs/2609.35236), [2604.19440](https://arxiv.org/abs/2604.19440), [2609.19799](https://arxiv.org/abs/2609.19799), [2602.16805](https://arxiv.org/abs/2602.16805).

## Reproduce

`python tests/test_core.py`, then the numbered scripts in [`analysis/`](analysis/). Scripts 01, 03, 06 and 08 to 12 run from the files in `data/`; the others download public logs. The lab notebook, including wrong turns, is in [`notes/`](notes/) and opens as an Obsidian vault.

Made by s-oogway with Claude Code. MIT license.
