"""Tests of "is this search learning, or drawing lottery tickets?"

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
import itertools
import math
from dataclasses import dataclass
import numpy as np

__all__ = ["record_flags", "record_probs", "poisson_binomial_pmf", "lottery_test",
           "p_new_best", "p_second_part_wins", "fit_theta", "LotteryResult", "drift_test", "DriftResult", "split_records"]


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

    theta=1 is the lottery without ties: m/(n+m), whatever the score distribution
    and however long the current dry spell is.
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


def split_records(scores) -> float:
    """Expected number of records if ties were broken at random.

    A score that equals the running best, as its k-th copy, counts 1/k.
    Without ties this is the ordinary number of records.
    """
    x = np.asarray(scores, float)
    if np.isnan(x).any():
        raise ValueError("scores contain NaN; drop or impute failed evaluations first")
    best, copies, total = -math.inf, 0, 0.0
    for v in x:
        if v > best:
            best, copies, total = v, 1, total + 1
        elif v == best:
            copies += 1
            total += 1 / copies
    return total


@dataclass
class DriftResult:
    runs: int
    bests: int    # strict new bests, first try included
    worsts: int   # strict new worsts, first try included
    excess: float  # bests - worsts with ties split fairly; this is what is tested
    p: float      # one-sided: P(this large an excess of bests | no direction)


def drift_test(runs, draws: int = 100_000, seed: int = 0) -> DriftResult:
    """Sign-flip test on (bests - worsts), ties split fairly, summed over runs.

    Exact enumeration up to 16 runs, otherwise `draws` random sign flips (fixed
    seed). Drop failed evaluations first. With k runs p cannot go below 2**-k.

    Assumes that without selection a run would be as likely to go up as down.
    It false-alarms when undirected change itself pushes scores up, e.g. when
    runs start next to a hard lower limit. It is conservative when most changes
    are harmful. Raw counts must not be tested directly: ties at the bottom hide
    worsts and make even a pure lottery look directed. Splitting ties removes
    that bias on average, but when nearly all scores sit at the minimum (90% or
    more, or pass/fail scores) a pure lottery is still rejected up to about 14%
    of the time at the 5% level. Do not use it on such logs.
    """
    runs = [np.asarray(x, float) for x in runs]
    d = np.array([split_records(x) - split_records(-x) for x in runs])
    if len(d) <= 16:
        signs = np.array(list(itertools.product((1, -1), repeat=len(d))))
        p = float(np.mean(signs @ d >= d.sum() - 1e-9))
    else:
        signs = np.random.default_rng(seed).choice([-1, 1], (draws, len(d)))
        p = float((np.sum(signs @ d >= d.sum() - 1e-9) + 1) / (draws + 1))
    return DriftResult(len(d), sum(int(record_flags(x).sum()) for x in runs),
                       sum(int(record_flags(-x).sum()) for x in runs), float(d.sum()), p)
