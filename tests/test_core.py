import random
import unittest
from fractions import Fraction as F

from bresc.core import (
    Target, chain_target, complete_target, flip,
    gibbs_random_scan, gibbs_systematic, parallel_gibbs, subset_parallel,
    remask_kernel, parallel_remask, mixture, compose, identity,
    rho_constant, rho_naive_confidence, rho_naive_token, rho_balanced,
    rho_scaled_confidence, rho_mixed, uncertainty, noisy_conditional,
    stationary, stationary_tv, db_residual, tv, tv_curve,
    expected_remasks,
)


def rho_antibalanced(c):
    c = F(c)
    def rho(t, i, x):
        return c / (uncertainty(t, i, x) + c)
    return rho


class TestExactKernels(unittest.TestCase):
    def test_sequential_kernels_exact_all_couplings(self):
        for J in [F(1), F(2), F(4), F(9)]:
            t = chain_target(3, J)
            self.assertEqual(stationary_tv(t, gibbs_random_scan(t)), 0)
            self.assertEqual(stationary_tv(t, gibbs_systematic(t)), 0)
            self.assertEqual(db_residual(t, gibbs_random_scan(t)), 0)
            self.assertEqual(stationary_tv(t, remask_kernel(t, rho_balanced(F(1, 4)))), 0)
            self.assertEqual(db_residual(t, remask_kernel(t, rho_balanced(F(1, 4)))), 0)

    def test_systematic_exact_but_not_reversible(self):
        # DB residual does not rank stationary bias: systematic scan has a
        # larger residual than parallel Gibbs yet is exact, parallel is not.
        t = chain_target(3, F(4))
        self.assertGreater(db_residual(t, gibbs_systematic(t)),
                           db_residual(t, parallel_gibbs(t)))
        self.assertEqual(stationary_tv(t, gibbs_systematic(t)), 0)
        self.assertEqual(stationary_tv(t, parallel_gibbs(t)), F(3, 10))

    def test_parallel_bias_grows_with_coupling(self):
        tvs = [stationary_tv(chain_target(3, J), parallel_gibbs(chain_target(3, J)))
               for J in [F(1), F(2), F(4), F(9)]]
        self.assertEqual(tvs, [F(0), F(1, 6), F(3, 10), F(2, 5)])

    def test_naive_confidence_bias_nonmonotone_in_coupling(self):
        tvs = []
        for J in [F(2), F(4), F(9)]:
            t = chain_target(3, J)
            tvs.append(stationary_tv(t, remask_kernel(t, rho_naive_confidence)))
        self.assertEqual(tvs[0], F(44, 225))
        self.assertEqual(tvs[1], F(1776, 7225))
        self.assertLess(tvs[2], tvs[1])  # strong coupling -> high confidence
        self.assertGreater(tvs[1], tvs[0])


class TestDriftBias(unittest.TestCase):
    def test_db_iff_rho_context_only_census(self):
        rng = random.Random(7)
        t = chain_target(2, F(3), [F(2), F(1, 2)])
        for _ in range(300):
            table = {(i, x): F(rng.randint(0, 8), 8)
                     for i in range(2) for x in t.states}
            rho = lambda tt, i, x, table=table: table[(i, x)]
            context_only = all(
                table[(i, x)] == table[(i, flip(x, i, 1 - x[i]))]
                for i in range(2) for x in t.states)
            self.assertEqual(db_residual(t, remask_kernel(t, rho)) == 0,
                             context_only)
        for _ in range(200):
            table = {}
            for i in range(2):
                for x in t.states:
                    table.setdefault((i, x[:i] + x[i + 1:]),
                                     F(rng.randint(0, 8), 8))
            rho = lambda tt, i, x, table=table: table[(i, x[:i] + x[i + 1:])]
            self.assertEqual(db_residual(t, remask_kernel(t, rho)), 0)

    def test_drift_without_coupling(self):
        # Independent but skewed: parallel Gibbs is exact, naive
        # confidence remasking still drifts (value-dependent rho).
        t = Target([(F(1), F(3)), (F(1), F(1)), (F(2), F(1))], {})
        self.assertEqual(stationary_tv(t, parallel_gibbs(t)), 0)
        self.assertEqual(
            stationary_tv(t, remask_kernel(t, rho_naive_confidence)),
            F(11, 50))
        self.assertEqual(
            stationary_tv(t, parallel_remask(t, rho_naive_confidence)),
            F(11, 50))

    def test_n1_closed_form_odds(self):
        # Stationary odds = rho(0) p(1) / (rho(1) p(0)).
        t = Target([(F(1), F(3))], {})
        pi = stationary(remask_kernel(t, rho_naive_token(F(1, 4), F(3, 4))))
        self.assertEqual(pi, [F(1, 2), F(1, 2)])
        self.assertEqual(pi[1] / pi[0],
                         F(1, 4) * F(3, 4) / (F(3, 4) * F(1, 4)))

    def test_slowing_naive_remasking_does_not_reduce_drift(self):
        # rho scaled by b is exactly the lazy kernel (1-b)I + bP:
        # same stationary distribution, only slower mixing.
        t = chain_target(3, F(4))
        base = remask_kernel(t, rho_scaled_confidence(F(1)))
        for b in [F(1, 8), F(1, 4), F(1, 2)]:
            Pb = remask_kernel(t, rho_scaled_confidence(b))
            self.assertEqual(Pb, mixture([(F(1) - b, identity(t)), (b, base)]))
            self.assertEqual(stationary_tv(t, Pb), stationary_tv(t, base))
            self.assertEqual(db_residual(t, Pb), b * db_residual(t, base))

    def test_balanced_part_dilutes_drift(self):
        t = chain_target(3, F(4))
        tvs = [stationary_tv(t, remask_kernel(t, rho_mixed(F(1, 2), b)))
               for b in [F(0), F(1, 8), F(1, 4), F(1, 2)]]
        self.assertEqual(tvs[0], 0)
        self.assertTrue(tvs[0] < tvs[1] < tvs[2] < tvs[3])


class TestStalenessBias(unittest.TestCase):
    def test_balanced_parallel_still_biased(self):
        # Balance fixes drift, not staleness.
        t = chain_target(3, F(4))
        self.assertEqual(stationary_tv(t, remask_kernel(t, rho_balanced(F(1, 4)))), 0)
        self.assertGreater(
            stationary_tv(t, parallel_remask(t, rho_balanced(F(1, 4)))), 0)

    def test_suppression_bias_is_linear_in_q(self):
        # Parallel remask with per-coordinate prob q: stationary bias
        # ~ q (not q^2), because mixing also slows like q.
        t = chain_target(3, F(4))
        tvs = {q: stationary_tv(t, parallel_remask(t, rho_constant(q)))
               for q in [F(1), F(1, 2), F(1, 4), F(1, 8), F(1, 16)]}
        self.assertEqual(tvs[F(1)], F(3, 10))
        self.assertEqual(tvs[F(1, 2)], F(24, 325))
        ratios = [tvs[q] / q for q in [F(1, 4), F(1, 8), F(1, 16)]]
        self.assertTrue(all(F(1, 10) < r < F(1, 8) for r in ratios))

    def test_independent_set_exact_coupled_set_not(self):
        t = chain_target(4, F(4))
        self.assertEqual(db_residual(t, subset_parallel(t, [0, 2])), 0)
        self.assertGreater(db_residual(t, subset_parallel(t, [0, 1])), 0)
        # Random colour class: same expected #updates (2) as independent
        # per-coordinate q=1/2, but exact where the latter is biased.
        P = mixture([(F(1, 2), subset_parallel(t, [0, 2])),
                     (F(1, 2), subset_parallel(t, [1, 3]))])
        self.assertEqual(stationary_tv(t, P), 0)
        self.assertEqual(db_residual(t, P), 0)
        self.assertGreater(
            stationary_tv(t, parallel_remask(t, rho_constant(F(1, 2)))), 0)
        block = compose(subset_parallel(t, [0, 2]), subset_parallel(t, [1, 3]))
        self.assertEqual(stationary_tv(t, block), 0)

    def test_allocation_direction_flips_in_parallel(self):
        # Uncertainty-weighted (balanced) allocation mixes marginally
        # faster sequentially at matched budget, but its parallel
        # stationary bias is worse than constant, which is worse than
        # anti-balanced (suppress uncertain parallel updates).
        t = chain_target(3, F(4))
        d0 = t.product_of_marginals()
        bal, const, anti = rho_balanced(F(1, 8)), rho_constant(F(2, 3)), rho_antibalanced(F(1, 4))
        tv_bal = tv_curve(t, remask_kernel(t, bal), d0, 10)[10]
        tv_const = tv_curve(t, remask_kernel(t, const), d0, 10)[10]
        self.assertLess(tv_bal, tv_const)
        par = [stationary_tv(t, parallel_remask(t, r)) for r in (bal, const, anti)]
        self.assertGreater(par[0], par[1])
        self.assertGreater(par[1], par[2])
        # anti-balanced is still context-only: sequential exact
        self.assertEqual(stationary_tv(t, remask_kernel(t, anti)), 0)


class TestFiniteHorizon(unittest.TestCase):
    def test_naive_optimal_stopping(self):
        # Naive remasking first approaches pi, then drifts away to its
        # biased stationary distribution: more rounds eventually hurt.
        for J, kmin in [(F(2), 2), (F(4), 3), (F(9), 5), (F(16), 6)]:
            t = chain_target(3, J)
            P = remask_kernel(t, rho_naive_confidence)
            curve = tv_curve(t, P, t.product_of_marginals(), 40)
            k = min(range(len(curve)), key=lambda i: curve[i])
            self.assertEqual(k, kmin)
            self.assertLess(curve[k], stationary_tv(t, P) / 4)
            self.assertLess(curve[k], curve[0])

    def test_balanced_curve_monotone_to_zero(self):
        t = chain_target(3, F(4))
        curve = tv_curve(t, remask_kernel(t, rho_balanced(F(1, 4))),
                         t.product_of_marginals(), 30)
        self.assertTrue(all(curve[i] >= curve[i + 1]
                            for i in range(len(curve) - 1)))
        self.assertLess(curve[30], F(1, 1000))

    def test_symmetry_artifact(self):
        # Symmetric chain: systematic scan hits pi exactly in 2 sweeps and
        # parallel Gibbs lands on its stationary law in 1 step from the
        # product-of-marginals init.  Skewed fields break both.
        t = chain_target(3, F(4))
        self.assertEqual(tv_curve(t, gibbs_systematic(t),
                                  t.product_of_marginals(), 2)[2], 0)
        cp = tv_curve(t, parallel_gibbs(t), t.product_of_marginals(), 2)
        self.assertEqual(cp[1], cp[2])
        ts = chain_target(3, F(4), [F(3), F(1, 2), F(2)])
        self.assertGreater(tv_curve(ts, gibbs_systematic(ts),
                                    ts.product_of_marginals(), 2)[2], 0)


class TestModelError(unittest.TestCase):
    def test_naive_cancels_model_error_beyond_crossover(self):
        t = chain_target(3, F(4))
        for eps, naive_wins in [(F(1, 10), False), (F(1, 4), False),
                                (F(2, 5), True), (F(1, 2), True)]:
            cond = noisy_conditional(t, eps)
            g = stationary_tv(t, gibbs_random_scan(t, cond))
            nv = stationary_tv(t, remask_kernel(t, rho_naive_confidence, cond))
            self.assertEqual(nv < g, naive_wins, f"eps={eps}")


class TestCensus(unittest.TestCase):
    def test_random_targets_ordering(self):
        rng = random.Random(11)
        par_gt = naive_gt = bp_best = 0
        n = 120
        for _ in range(n):
            h = [(F(1), F(rng.randint(1, 6), rng.randint(1, 6)))
                 for _ in range(3)]
            J = {(0, 1): F(rng.randint(1, 8), rng.randint(1, 4)),
                 (1, 2): F(rng.randint(1, 8), rng.randint(1, 4)),
                 (0, 2): F(rng.randint(1, 4), rng.randint(1, 4))}
            t = Target(h, J)
            tv_par = stationary_tv(t, parallel_gibbs(t))
            tv_naive = stationary_tv(t, remask_kernel(t, rho_naive_confidence))
            tv_bp = stationary_tv(t, parallel_remask(t, rho_balanced(F(1, 4))))
            par_gt += tv_par > tv_naive
            naive_gt += tv_naive > tv_par
            bp_best += tv_bp < tv_par and tv_bp < tv_naive
        self.assertEqual((par_gt, naive_gt), (51, 69))
        self.assertEqual(bp_best, 118)  # 119/120 vs each rival separately


if __name__ == "__main__":
    unittest.main()
