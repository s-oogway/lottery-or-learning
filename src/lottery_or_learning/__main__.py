"""lottery-or-learning LOG [LOG ...] [--column NAME] [--minimize]"""
import argparse, csv, math, sys
from .core import drift_test, fit_theta, lottery_test, p_new_best, record_flags


def read(path, column, sep):
    if path == "-":
        text = sys.stdin.read()
    else:
        with open(path, newline="", errors="replace") as f:
            text = f.read()
    rows = [r for r in csv.reader(text.splitlines(), delimiter=sep) if any(c.strip() for c in r)]
    if not rows:
        return []
    if column is None:
        col, body = 0, rows
    else:
        head = [h.strip() for h in rows[0]]
        if column not in head:
            sys.exit(f"no column {column!r}; found: {', '.join(head)}")
        col, body = head.index(column), rows[1:]
    out = []
    for r in body:
        try:
            v = float(r[col])
        except (ValueError, IndexError):
            v = math.nan
        out.append(v)
    return out


def summarize(path, x):
    r, f = lottery_test(x), record_flags(x)
    th = fit_theta(f)
    print(f"{path}")
    print(f"  evaluations {r.n} ({sum(v == -math.inf for v in x)} failed), new bests {r.records}, a lottery would give {r.expected:.1f}, p = {r.p_more:.3g}")
    print(f"  dry spell now {len(x) - 1 - max(i for i, b in enumerate(f) if b)}; chance of a new best if you double the budget: "
          f"{p_new_best(r.n, r.n):.0%} for a lottery, roughly {p_new_best(r.n, r.n, th):.0%} at this run's rate")
    if r.n >= 20 and r.records > r.n / 3:
        print("  WARNING: over a third of rows are new bests. Were failed or discarded attempts left out of the log?")
    return r


def main(argv=None):
    p = argparse.ArgumentParser(prog="lottery-or-learning", description="Is this search learning, or drawing lottery tickets?")
    p.add_argument("log", nargs="+", help="CSV/TSV, one row per evaluation, in order; give several runs of the same system if you can")
    p.add_argument("--column", help="score column (default: first column, no header)")
    p.add_argument("--minimize", action="store_true", help="lower is better")
    p.add_argument("--fail-at-or-below", type=float, metavar="V", help="treat raw scores <= V as failures (e.g. 0 for a crash)")
    p.add_argument("--keep-first", action="store_true", help="keep row 1 (by default it is dropped as the hand-made baseline)")
    p.add_argument("--sep", help="delimiter (default: tab for .tsv, else comma)")
    a = p.parse_args(argv)
    fail = lambda v: not math.isfinite(v) or (a.fail_at_or_below is not None and v <= a.fail_at_or_below)
    runs, results = [], []
    for path in a.log:
        raw = read(path, a.column, a.sep or ("\t" if path.endswith(".tsv") else ","))
        x = [-math.inf if fail(v) else (-v if a.minimize else v) for v in raw]
        if not a.keep_first:
            x = x[1:]
        ok = [v for v in x if v != -math.inf]
        if len(ok) < 5:
            print(f"{path}\n  skipped: fewer than 5 successful evaluations")
            continue
        results.append(summarize(path, x))
        runs.append(ok)
    if not runs:
        sys.exit("no usable logs")
    print()
    k = sum(r.p_more < .05 for r in results)
    print(f"Lottery test: {k} of {len(runs)} runs improve more often than independent draws would (about 1 in 20 would by luck).")
    if len(runs) < 5:
        print("With fewer than 5 runs this cannot tell learning from drift: scores that wander without any selection also pass it.")
        return
    d = drift_test(runs)
    print(f"Drift test:   excess of new bests over new worsts, ties split: {d.excess:+.1f}, p = {d.p:.3g} (untied counts: {d.bests} and {d.worsts}).")
    sparse = sum(len(set(x)) < 5 or x.count(min(x)) >= .9 * len(x) for x in runs)
    if sparse:
        print(f"WARNING: {sparse} runs have almost no distinct scores. The drift test false-alarms on such logs.")
    if d.p < .05:
        print("=> The search moves in the right direction, beyond luck and beyond aimless drift.")
        print("   Not valid if runs start next to a hard lower limit, or if the evaluator changed during the run.")
    else:
        print("=> No sign of direction. Check that scores actually reach the part that picks what to try next.")


if __name__ == "__main__":
    main()
