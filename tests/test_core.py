import itertools, math, sys, pathlib, unittest
import numpy as np
sys.path.insert(0, str(pathlib.Path(__file__).parents[1] / "src"))
from lottery_or_learning import *

class T(unittest.TestCase):
    def test_exact_null_by_brute_force(self):
        for xs in ([1,2,3,4,5,6], [1,1,2,2,3,3], [0,0,0,0,5,7], [2,2,2,2], [1,2,2,3,3,3,4]):
            perms = list(itertools.permutations(xs))
            h = np.bincount([record_flags(p).sum() for p in perms], minlength=len(xs)+1)/len(perms)
            pmf = poisson_binomial_pmf(record_probs(xs)); pmf = np.pad(pmf, (0, len(h)-len(pmf)))
            np.testing.assert_allclose(h, pmf, atol=1e-12)
            for n in range(1, len(xs)):
                w = np.mean([max(p[n:]) > max(p[:n]) for p in perms])
                self.assertAlmostEqual(w, p_second_part_wins(xs, n), places=12)
    def test_dry_spell_is_irrelevant_under_lottery(self):
        # among orderings of 7 distinct scores, P(new best in last 3) is the same for every dry spell
        by = {}
        for p in itertools.permutations(range(7)):
            f = record_flags(p); d = 3 - max(i for i in range(4) if f[i])
            by.setdefault(d, []).append(f[4:].any())
        for v in by.values(): self.assertAlmostEqual(np.mean(v), 3/7, places=12)
    def test_p_new_best(self):
        self.assertAlmostEqual(p_new_best(50, 50), .5); self.assertAlmostEqual(p_new_best(10, 30), .75)
        q = 1 - np.prod([1 - 2.5/(2.5+i-1) for i in range(11, 21)])
        self.assertAlmostEqual(p_new_best(10, 10, 2.5), q)
    def test_harmonic(self):
        r = lottery_test(np.random.default_rng(0).normal(size=100))
        self.assertAlmostEqual(r.expected, sum(1/i for i in range(1, 101)))
    def test_nan(self):
        with self.assertRaises(ValueError): lottery_test([1, float("nan")])

class CLI(unittest.TestCase):
    def run_cli(self, text, *args):
        import tempfile, io, contextlib, os
        from lottery_or_learning.__main__ import main
        with tempfile.NamedTemporaryFile("w", suffix=".tsv", delete=False) as f: f.write(text)
        o = io.StringIO()
        with contextlib.redirect_stdout(o): main([f.name, *args])
        os.unlink(f.name); return o.getvalue()
    def test_minimize_crash_and_baseline(self):
        t = "id\tloss\n" + "\n".join(f"{i}\t{v}" for i, v in enumerate([9, 5, 0, 4, 6, "crash", 3, 7]))
        o = self.run_cli(t, "--column", "loss", "--minimize", "--fail-at-or-below", "0")
        self.assertIn("evaluations 7 (2 failed), new bests 3,", o); self.assertIn("cannot tell learning from drift", o)
    def test_censored_log_warns(self):
        o = self.run_cli("s\n" + "\n".join(map(str, range(30))), "--column", "s"); self.assertIn("WARNING", o)

class Drift(unittest.TestCase):
    def test_exact_against_enumeration(self):
        import itertools
        from lottery_or_learning import drift_test
        rng = np.random.default_rng(3); runs = [rng.normal(size=12) + .2 * np.arange(12) for _ in range(6)]
        n = lambda x: sum(v > max(x[:i], default=-np.inf) for i, v in enumerate(x))
        d = [n(x) - n(-x) for x in runs]
        brute = np.mean([sum(a * b for a, b in zip(s, d)) >= sum(d) for s in itertools.product((1, -1), repeat=6)])
        self.assertAlmostEqual(drift_test(runs).p, brute)
    def test_ties_do_not_fake_direction(self):
        """found by the Gemini Neon audit: raw counts reject a tied lottery about 90-100% of the time"""
        from lottery_or_learning import drift_test, split_records
        rng = np.random.default_rng(5)
        for g in (lambda: rng.poisson(2, 60), lambda: np.maximum(0, rng.normal(size=60))):
            self.assertLess(np.mean([drift_test([g() for _ in range(10)]).p < .05 for _ in range(200)]), .11)
        x = [0, 0, 1, 1, 1, 0]   # random tie-breaking, enumerated: every order of the copies equally likely
        brute = np.mean([record_flags(np.array(x) + 1e-3 * np.array(e)).sum() for e in itertools.permutations(range(6))])
        self.assertAlmostEqual(split_records(x), brute)
    def test_split_records_rejects_nan(self):
        from lottery_or_learning import split_records
        with self.assertRaises(ValueError): split_records([1.0, float("nan"), 2.0])
    def test_drift_is_not_learning(self):
        """no selection: the lottery test is fooled, the drift test is not"""
        from lottery_or_learning import drift_test
        rng = np.random.default_rng(4)
        def tree():
            x = [0.]
            for _ in range(100): x.append(x[rng.integers(len(x))] + rng.normal())
            return np.array(x[1:])
        p, fooled = [], []
        for _ in range(150):
            R = [tree() for _ in range(10)]; p.append(drift_test(R).p < .05); fooled += [lottery_test(x).p_more < .05 for x in R]
        self.assertLess(np.mean(p), .10); self.assertGreater(np.mean(fooled), .15)

if __name__ == "__main__":
    unittest.main()
