"""Exact tests of "is this search learning, or drawing lottery tickets?"

Null 1 (the lottery, `lottery_test`, one run): the scores are exchangeable, i.e. every ordering
of the observed scores was equally likely. I.i.d. draws from ANY distribution
satisfy this. Higher score = better. A *record* is a score strictly greater
than every earlier score.

Null 2 (undirected drift, `drift_test`, several runs): scores may depend on each
other, e.g. children inherit a random parent's score, but turning every score
upside down would be equally likely. Rejecting null 1 alone is NOT evidence of
learning, because plain drift rejects it too.
"""
from __future__ import annotations
import math
from dataclasses import dataclass
import numpy as np

__all__ = ["record_flags", "record_probs", "poisson_binomial_pmf", "lottery_test",
           "p_new_best", "p_second_part_wins", "fit_theta", "LotteryResult", "drift_test", "DriftResult"]


def record_flags(scores) -> np.ndarray:
    x = np.asarray(scores, float)
    if np.isnan(x).any():
        raise ValueError("scores contain NaN; drop or impute failed evaluations first")
    out = np.ones(len(x), bool)
    if len(x) > 1:
        out[1:] = x[1:] > np.maximum.accumulate(x)[:-1]
    return out


def record_probs(scores) -> np.ndarray:
    """P(distinct value v is ever a record) over random orderings, ties exact.

    v is a strict record iff the first arrival among all scores >= v equals v,
    so the probability is count(v) / count(>= v), independently across v.
    """
    _, c = np.unique(np.asarray(scores, float), return_counts=True)
    at_least = np.cumsum(c[::-1])[::-1]
    return c / at_least


def poisson_binomial_pmf(p) -> np.ndarray:
    pmf = np.array([1.0])
    for q in np.asarray(p, float):
        pmf = np.convolve(pmf, [1 - q, q])
    return pmf


@dataclass
class LotteryResult:
    n: int
    records: int
    expected: float
    p_more: float   # P(>= records | lottery): small => improves more often than luck
    p_fewer: float  # P(<= records | lottery): small => front-loaded / deteriorating

    @property
    def ratio(self):
        return self.records / self.expected


def lottery_test(scores) -> LotteryResult:
    x = np.asarray(scores, float)
    r = int(record_flags(x).sum())
    p = record_probs(x)
    pmf = poisson_binomial_pmf(p)
    return LotteryResult(len(x), r, float(p.sum()),
                         float(min(1, pmf[r:].sum())), float(min(1, pmf[:r + 1].sum())))


def p_new_best(n: int, m: int, theta: float = 1.0) -> float:
    """P(at least one new best in the next m evaluations after n).

    theta=1 is the lottery: m/(n+m), whatever the score distribution and however
    long the current dry spell is.
    """
    return -math.expm1(math.lgamma(n + m) - math.lgamma(n)
                       + math.lgamma(n + theta) - math.lgamma(n + m + theta))


def p_second_part_wins(scores, n: int) -> float:
    """Tie-exact P(max(scores[n:]) > max(scores[:n])) over random orderings."""
    x = np.asarray(scores, float)
    N, c = len(x), int((x == x.max()).sum())
    return math.comb(N - c, n) / math.comb(N, n)


def fit_theta(flags, prior_sd: float = 1.0) -> float:
    """Posterior mode of theta, P(record at i) = theta/(theta+i-1), log-normal prior at 1."""
    f = np.asarray(flags, bool)[1:]
    i = np.arange(1, len(f) + 1)
    g = np.linspace(-4, 4, 1601)
    t = np.exp(g)[:, None]
    ll = np.where(f, np.log(t / (t + i)), np.log(i / (t + i))).sum(1) - g**2 / (2 * prior_sd**2)
    return float(np.exp(g[ll.argmax()]))


@dataclass
class DriftResult:
    runs: int
    bests: int
    worsts: int
    p: float  # P(this large an excess of bests over worsts | no direction)


def drift_test(runs) -> DriftResult:
    """Exact sign-flip test on (new bests - new worsts), summed over runs.

    Drop failed evaluations first: a pile of identical floor scores hides worsts.
    Needs several runs; with k runs p cannot go below 2**-k.
    """
    q = [(int(record_flags(x).sum()), int(record_flags(-np.asarray(x, float)).sum())) for x in runs]
    pmf = {0: 1.0}
    for b, w in q:
        new = {}
        for v, p in pmf.items():
            for d in (b - w, w - b):
                new[v + d] = new.get(v + d, 0.0) + p / 2
        pmf = new
    total = sum(b - w for b, w in q)
    return DriftResult(len(q), sum(b for b, _ in q), sum(w for _, w in q),
                       min(1.0, sum(p for v, p in pmf.items() if v >= total)))
