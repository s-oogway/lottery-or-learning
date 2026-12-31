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
        self.assertIn("evaluations        7   (2 failed)", o); self.assertIn("new bests          3 ", o)
    def test_censored_log_warns(self):
        o = self.run_cli("s\n" + "\n".join(map(str, range(30))), "--column", "s"); self.assertIn("WARNING", o)

if __name__ == "__main__":
    unittest.main()
