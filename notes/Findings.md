# Findings
| Claim | How sure | Evidence |
|---|---|---|
| SkyDiscover's ShinkaEvolve bridge marks every program incorrect | High | Code, no-LLM reproduction, controlled test, review by a second agent |
| All 18 EvoTrace ShinkaEvolve runs were affected | High | All 18 raw logs; 1,872 of 1,872 programs `correct=False` |
| Writing `correct.json` restores directed search | High on the toy task, untested with an LLM | 20 of 20 seeds end higher |
| Most public agent runs beat a lottery and beat drift | Fairly high | EvoTrace, autoresearch, FrugalEvo. EvoX is weak |
| In EvoTrace the direction is gone by the second half | Medium: exploratory | 388 bests, 390 worsts |
| Nobody did this before | Unknown | Searched, found nothing |

## Wrong turns
- First reading was "beats the lottery = learning". False: drift without selection beats it too. Fixed with the drift test.
- Suspected FrugalEvo had the same bug. It does not; it became the positive control.
- "Dry spells carry information" and "the forecast beats a coin flip" did not hold on EvoTrace, though both did on autoresearch.

## Next
- Rerun a few EvoTrace ShinkaEvolve tasks with the fix and a real LLM (costs money).
- Does the second-half stall hold in runs of 500+ tries?
- Report upstream: drafts in `upstream/`, not sent.
