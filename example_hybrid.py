"""Run a bounded 10-dimensional optimization with an exact evaluation budget."""
import numpy as np
from wsoa_hybrid import minimize


class ShiftedRastrigin:
    dim = 10
    lb, ub = -5.12, 5.12

    def evaluate(self, x):
        z = x - 0.3
        return np.sum(z*z + 10*(1-np.cos(2*np.pi*z)))


if __name__ == "__main__":
    result = minimize(ShiftedRastrigin(), budget=6000, seed=42, max_iter=90)
    print(f"Minimum found: {result.fitness:.8g}")
    print(f"Position: {result.position}")
    print(f"Evaluations: {result.global_evals} population + "
          f"{result.polish_evals} refinement = {result.n_evals}")
