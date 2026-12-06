import unittest

import numpy as np

from warring_states_algorithm import Individual, State, WarringStatesOptimizationAlgorithm


class StagnationTests(unittest.TestCase):
    def test_signed_progress(self):
        for start in [-100., 0., 100.]:
            with self.subTest(start=start):
                ind = Individual(np.zeros(1), start)
                state = State('Qin', 0, [ind], -1, 1)
                for value, expected in [(start, 0), (start, 1), (start + 1, 2),
                                        (start - 1, 0), (start - 1.00001, 1)]:
                    ind.fitness = value
                    state.update_stats()
                    state.update_stats()
                    state.record_generation()
                    self.assertEqual(state.stagnation, expected)

    def test_flat_landscape_counts_generations(self):
        class Flat:
            dim, lb, ub = 3, -np.ones(3), np.ones(3)

            def evaluate(self, pos):
                return -100.

        algo = WarringStatesOptimizationAlgorithm(pop_size=70, max_iter=10,
                                                   unify_ratio=.8, verbose=False)
        self.addCleanup(np.random.set_state, np.random.get_state())
        np.random.seed(42)
        algo.optimize(Flat())
        self.assertEqual([s.stagnation for s in algo.states], [8] * 7)


if __name__ == '__main__':
    unittest.main()
