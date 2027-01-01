# Findings
| Claim | How sure | Evidence |
|---|---|---|
| SkyDiscover's ShinkaEvolve bridge marks every program incorrect | High | Code, no-LLM reproduction, controlled test, two independent reviews (Claude agent, Gemini Neon) |
| All 18 EvoTrace ShinkaEvolve runs were affected | High | All 18 raw logs; 1,872 of 1,872 stored programs `correct=False` (1,800 evaluated plus 72 copies of the seeds) |
| Writing `correct.json` restores directed search | High on the toy task, untested with an LLM | 20 of 20 seeds end higher |
| Most public agent runs beat a lottery and beat drift | Fairly high, if runs do not start at a hard floor | EvoTrace, autoresearch (cleaned), FrugalEvo. EvoX is weak |
| Second half of EvoTrace runs: math still improves, ALE-Bench does not | Medium: exploratory | Math 247 bests, 201 worsts; ALE 141, 189 |
| Nobody did this before | Unknown | Searched, found nothing |

## Wrong turns
- First reading was "beats the lottery = learning". False: drift without selection beats it too. Fixed with the drift test.
- Said all EvoTrace progress stops halfway. False: it pooled math (still rising) with ALE (falling). Found by Gemini Neon.
- First drift test ignored ties and rejected tied lotteries 90-100% of the time. Found by Gemini Neon, fixed.
- Claimed exact tie handling was new. Myers and Wilf did it in 2007.
- Suspected FrugalEvo had the same bug. It does not; it became the positive control.
- "Dry spells carry information" and "the forecast beats a coin flip" did not hold on EvoTrace, though both did on autoresearch.

## Next
- Rerun a few EvoTrace ShinkaEvolve tasks with the fix and a real LLM (costs money).
- Why do ALE runs stop improving? Would runs of 500+ tries look different?
- Reported upstream 31 Dec 2026: [SkyDiscover issue 116](https://github.com/skydiscover-ai/skydiscover/issues/116), [EvoTrace discussion 1](https://huggingface.co/datasets/ZIB-IOL/EvoTrace/discussions/1). A fix by someone else is open as [SkyDiscover pull request 117](https://github.com/skydiscover-ai/skydiscover/pull/117) (1 Jan 2027, not merged when checked); ours was not sent. Watch for replies.
