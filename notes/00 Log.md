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
