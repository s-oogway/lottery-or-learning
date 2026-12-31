# Pre-registration
Committed before any record statistic was computed on real data. Up to now I have only looked at row counts, distinct-value counts, field names, and seed/migration structure.

## Question
A best-so-far curve always rises. How much of that rise is the agent *learning*, and how much is it drawing more tickets?

**Lottery null.** The scores are exchangeable. Then, for any score distribution: number of records is Poisson-binomial (exact with ties); P(new best in next m | n done) = m/(n+m); so **doubling the budget is a coin flip**; and the current dry spell carries **no** information.

## Data
- **D1 EvoTrace** (CC BY 4.0). Draws = rows with numeric `combined_score`, excluding seed programs (`iteration_found == 0`) and rows flagged `migrant`; order = `iteration_found`, then file order. GEPA accepted and rejected rows both count.
- **D2 autoresearch in the wild.** `results.tsv` files with a `val_bpb` column found by GitHub code search. Lower is better, sign flipped. First row (baseline) excluded. Crashes / non-positive values = worst possible score. Logs sharing their first 5 scores with an already included log are dropped as copies.
- Include a run if it has >= 20 draws and >= 5 distinct scores.
- D2 is not opened until the D1 results are committed. The code is then frozen except for file parsing.

## Tests and my predictions
| id | Test | Prediction |
|---|---|---|
| H1 primary | Per-run exact test, too many records, p < .05; and pooled records / expected | 30-60% of runs reject; pooled ratio > 1.3 |
| H2 primary | Coin flip: split draws at n = floor(N/2); does the second half strictly beat the first? Pooled against the tie-exact lottery probability, two-sided | Observed > lottery |
| H3 | Records counted *inside* the second half alone, as if it were a fresh run | Ratio lower than in the first half, near 1 |
| H4 | At n = floor(N/2): does a long dry spell (>= median of d/n) lower P(new best in second half)? Permutation test across runs | Yes, but because runs differ |
| H5 | Forecast "new best in second half" from first half only: fitted theta vs coin flip, mean log loss, bootstrap over runs | theta wins |

Sensitivity: drop failures; include seed; by backend, problem type and model. Everything else is labelled exploratory.

## What would make me drop it
- Size above 5% or power below 50% against a plain hill-climber at N=100. **Checked: size <= 4.7%, power >= 98%. Continue.**
- The same test and result already published.

A null result (agents look like lotteries) and a positive one are both reportable.
