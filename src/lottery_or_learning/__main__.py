"""lottery-or-learning LOG [--column NAME] [--minimize]"""
import argparse, csv, math, sys
from .core import fit_theta, lottery_test, p_new_best, record_flags


def read(path, column, sep):
    f = sys.stdin if path == "-" else open(path, newline="", errors="replace")
    rows = [r for r in csv.reader(f, delimiter=sep) if any(c.strip() for c in r)]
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


def main(argv=None):
    p = argparse.ArgumentParser(prog="lottery-or-learning", description="Is this search learning, or drawing lottery tickets?")
    p.add_argument("log", help="CSV/TSV with one row per evaluation, in order ('-' for stdin)")
    p.add_argument("--column", help="score column (default: first column, no header)")
    p.add_argument("--minimize", action="store_true", help="lower is better")
    p.add_argument("--fail-at-or-below", type=float, metavar="V", help="treat scores <= V as failures (e.g. 0 for a crash)")
    p.add_argument("--keep-first", action="store_true", help="keep row 1 (by default it is dropped as the hand-made baseline)")
    p.add_argument("--sep", help="delimiter (default: tab for .tsv, else comma)")
    a = p.parse_args(argv)
    raw = read(a.log, a.column, a.sep or ("\t" if a.log.endswith(".tsv") else ","))
    fail = lambda v: not math.isfinite(v) or (a.fail_at_or_below is not None and v <= a.fail_at_or_below)
    x = [-math.inf if fail(v) else (-v if a.minimize else v) for v in raw]
    if not a.keep_first:
        x = x[1:]
    if len(x) < 5:
        sys.exit("need at least 5 evaluations")
    r, f = lottery_test(x), record_flags(x)
    dry = len(x) - 1 - max(i for i, b in enumerate(f) if b)
    th = fit_theta(f)
    print(f"evaluations        {r.n}   ({sum(v == -math.inf for v in x)} failed)")
    print(f"new bests          {r.records}   (a lottery would give {r.expected:.1f})")
    print(f"p(lottery)         {r.p_more:.3g}")
    print(f"learning strength  theta = {th:.2f}   (1 = lottery)")
    print(f"current dry spell  {dry}")
    print(f"P(new best if you double the budget): lottery {p_new_best(r.n, r.n):.0%}, at this theta roughly {p_new_best(r.n, r.n, th):.0%}")
    print("  (the theta forecast ran too low for weak-looking runs in our data; see README)")
    if r.records / r.n > 1 / 3 and r.n >= 20:
        print("WARNING: over a third of rows are new bests. Were failed or discarded attempts left out of the log? That fakes learning.")
    if r.p_more < .05:
        print("=> New bests come more often than luck allows: the search is building on what it found.")
    else:
        print("=> Cannot be told apart from drawing independent lottery tickets. With one short run that may just be low power;"
              "\n   if several runs of the same system look like this, check that its feedback loop is actually connected.")


if __name__ == "__main__":
    main()
