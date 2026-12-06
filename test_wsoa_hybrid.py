"""Budget, RNG isolation, and phase-boundary regression tests for WSOA hybrid."""
import unittest

import numpy as np

from warring_states_algorithm import WarringStatesOptimizationAlgorithm
from wsoa_hybrid import minimize


class RecordingObjective:
    dim = 3
    lb = np.array([-2., 1., -10.])
    ub = np.array([3., 8., -4.])
    target = np.array([1., 4., -7.])

    def __init__(self):
        self.points = []
        self.values = []

    @staticmethod
    def value(x):
        return float(np.sum((x - RecordingObjective.target)**2) - 10)

    def evaluate(self, x):
        self.points.append(np.copy(x))
        self.values.append(self.value(x))
        return self.values[-1]


class HybridTests(unittest.TestCase):
    def setUp(self):
        self.addCleanup(np.random.set_state, np.random.get_state())

    def assert_result_matches_calls(self, objective, result, budget):
        points = np.asarray(objective.points)
        self.assertEqual(len(points), budget)
        self.assertEqual(result.n_evals, budget)
        self.assertEqual(result.global_evals + result.polish_evals, budget)
        self.assertTrue(np.all(points >= objective.lb))
        self.assertTrue(np.all(points <= objective.ub))
        np.testing.assert_array_equal(result.history,
                                      np.minimum.accumulate(objective.values))
        self.assertEqual(result.fitness, min(objective.values))
        self.assertEqual(result.fitness, objective.value(result.position))

    def test_small_and_odd_budgets_no_unreported_evaluations(self):
        for budget, fraction in [(1, .25), (3, .99), (17, .25),
                                 (57, .5), (145, 0), (301, .25)]:
            with self.subTest(budget=budget, fraction=fraction):
                f = RecordingObjective()
                result = minimize(f, budget=budget, seed=19,
                                  polish_fraction=fraction)
                self.assert_result_matches_calls(f, result, budget)
                self.assertEqual(result.polish_evals, int(budget*fraction))

    def test_core_early_termination_spends_remaining_budget(self):
        f = RecordingObjective()
        result = minimize(f, budget=415, max_iter=1, seed=7,
                          polish_fraction=0)
        self.assertEqual(result.global_evals, 415)
        self.assert_result_matches_calls(f, result, 415)

    def test_repeatability_and_global_rng_restoration(self):
        # Include NumPy's cached normal variate in the state comparison.
        np.random.seed(17)
        np.random.standard_normal()
        before = np.random.get_state()
        for seed in (0, None):
            with self.subTest(seed=seed):
                a, b = RecordingObjective(), RecordingObjective()
                minimize(a, budget=177, seed=seed)
                minimize(b, budget=177, seed=seed)
                if seed is not None:
                    np.testing.assert_array_equal(a.points, b.points)
                after = np.random.get_state()
                self.assertEqual(before[0], after[0])
                np.testing.assert_array_equal(before[1], after[1])
                self.assertEqual(before[2:], after[2:])

    def test_revised_prefix_and_coordinate_tail(self):
        # Compare actual evaluation points, including the transition from the
        # archived best to +/- trials. An interrupted sweep uses the odd budget.
        budget, prefix = 245, 184
        class EndOfPrefix(Exception):
            pass

        class Reference(RecordingObjective):
            def evaluate(self, x):
                if len(self.points) == prefix:
                    raise EndOfPrefix
                return super().evaluate(x)

        reference = Reference()
        np.random.seed(5)
        with self.assertRaises(EndOfPrefix):
            WarringStatesOptimizationAlgorithm(pop_size=70, max_iter=90,
                                               verbose=False).optimize(reference)
        points, values = reference.points, reference.values
        idx = np.argmin(values)
        x, best = points[idx].copy(), values[idx]
        step = .02 * (reference.ub - reference.lb)
        while len(points) < budget:
            initial_best = best
            for j in range(reference.dim):
                base = x.copy()
                for sign in (1., -1.):
                    trial = base.copy()
                    trial[j] = np.clip(base[j]+sign*step[j],
                                       reference.lb[j], reference.ub[j])
                    val = reference.value(trial)
                    points.append(trial)
                    if val < best:
                        x, best = trial, val
                    if len(points) == budget:
                        break
                if len(points) == budget:
                    break
            if best == initial_best:
                step *= .5
        actual = RecordingObjective()
        result = minimize(actual, budget=budget, seed=5, max_iter=90)
        self.assertEqual(result.global_evals, prefix)
        np.testing.assert_array_equal(points, actual.points)
        self.assertEqual(best, result.fitness)

    def test_invalid_inputs_before_first_evaluation(self):
        for options in [dict(budget=0), dict(budget=2.1),
                        dict(budget=11,pop_size=6), dict(budget=1,max_iter=0),
                        dict(budget=11,polish_fraction=-.1),
                        dict(budget=11,polish_fraction=1)]:
            with self.subTest(options=options):
                f = RecordingObjective()
                with self.assertRaises((ValueError, TypeError)):
                    minimize(f, **options)
                self.assertFalse(f.points)
        for lb in [np.array([0., 0.]), np.array([np.nan, 1., -10.]),
                   np.array([3., 1., -10.])]:
            with self.subTest(lb=lb):
                f = RecordingObjective()
                f.lb = lb
                with self.assertRaises((ValueError, TypeError)):
                    minimize(f, budget=5)
                self.assertFalse(f.points)

    def test_objective_failure_propagates_and_restores_rng(self):
        class Broken(RecordingObjective):
            def evaluate(self, x):
                raise RuntimeError('sensor unavailable')

        np.random.seed(48)
        expected = np.random.random(10)
        np.random.seed(48)
        with self.assertRaisesRegex(RuntimeError, 'sensor unavailable'):
            minimize(Broken(), budget=23, seed=31)
        np.testing.assert_array_equal(np.random.random(10), expected)

    def test_nonfinite_or_vector_values_rejected(self):
        for bad in (np.nan, np.inf, np.array([1., 2.])):
            with self.subTest(bad=bad):
                f = RecordingObjective()
                f.evaluate = lambda x: bad
                with self.assertRaises((ValueError, TypeError)):
                    minimize(f, budget=5, seed=4)


if __name__ == '__main__':
    unittest.main()
