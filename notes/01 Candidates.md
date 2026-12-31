# Candidates (written before searching)

| id | Question | Why it might be new | Cheap kill-test |
|---|---|---|---|
| A | Given only a best-so-far curve, can you tell a *learning* search agent from one drawing i.i.d. lottery tickets? | Record theory gives a distribution-free null: P(record at step n)=1/n for ANY continuous score distribution. Not aware of use on AI agents | Prior art; do public logs exist; does the test have power at N=20-200 |
| B | Smallest MDPs that provably break a given RL algorithm, by exhaustive search in exact arithmetic | Known counterexamples are hand-made | Prior art; is the space enumerable |
| C | Which collapsed / non-Gaussian representations pass a sliced-Gaussianity (SIGReg-style) JEPA regulariser at practical batch sizes | Regulariser is recent | Prior art; quick numerical attack |

Source sentence for A, from the notes: "a rising best-so-far score looks the same whether the system is learning or just drawing more lottery tickets."
