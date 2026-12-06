"""Independent 20D tests of the public hybrid API against the corrected WSOA.

Run from the repository root:
    OPENBLAS_NUM_THREADS=1 python benchmarks/hybrid_holdout.py --workers 3
Only NumPy and this repository are needed. CSV files are written after all checks.
"""
import argparse
import csv
import hashlib
import itertools
import sys
from collections import defaultdict
from multiprocessing import Pool
from pathlib import Path
from statistics import median

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from comparison_algorithms import de_optimize
from warring_states_algorithm import WarringStatesOptimizationAlgorithm

FAMILIES = ('rastrigin', 'griewank', 'rosenbrock')
SEEDS = range(30, 40)
INSTANCES = (14013, 31817)
DIM, POP, ITERS, BUDGET, PREFIX = 20, 70, 90, 6000, 4500


class StopBaseline(Exception):
    """The pure WSOA comparator has evaluated its last allowed point."""


class Instance:
    """The optimum is zero at a hidden feasible interior shift."""
    dim = DIM

    def __init__(self, family, instance):
        width = {'rastrigin': 5.12, 'griewank': 600., 'rosenbrock': 3.}[family]
        self.lb = np.full(DIM, -width)
        self.ub = -self.lb
        rng = np.random.default_rng(instance)
        self.shift = rng.uniform(-.4, .4, DIM) * width
        q, r = np.linalg.qr(rng.normal(size=(DIM, DIM)))
        self.rotation = q * np.sign(np.diag(r))
        self.family = family
        self.roots = np.sqrt(np.arange(1, DIM+1))
        self.evals = 0
        self.best = float('inf')
        self.prefix = hashlib.sha256()

    def value(self, x):
        z = self.rotation @ (x - self.shift)
        if self.family == 'rastrigin':
            return float(np.sum(z*z + 10*(1-np.cos(2*np.pi*z))))
        if self.family == 'griewank':
            return float(np.dot(z,z)/4000 + (1-np.prod(np.cos(z/self.roots))))
        y = 1 + z
        return float(np.sum(100*(y[1:] - y[:-1]**2)**2 + z[:-1]**2))

    def evaluate(self, x):
        if self.evals >= BUDGET:
            raise StopBaseline
        self.evals += 1
        value = self.value(x)
        if self.evals <= PREFIX:
            self.prefix.update(np.asarray(x, dtype='<f8').tobytes())
        self.best = min(self.best, value)
        return value


def run_one(task):
    family, instance, seed = task
    f = Instance(family, instance)
    np.random.seed(seed)
    pure = WarringStatesOptimizationAlgorithm(pop_size=POP, max_iter=ITERS, verbose=False)
    try:
        pure.optimize(f)
    except StopBaseline:
        pass
    if f.evals != BUDGET:
        raise RuntimeError(f'Baseline ended at {f.evals} evaluations')
    g = Instance(family, instance)
    x, result = hybrid_solve(g, seed)
    if g.evals != BUDGET or g.best != result or g.value(x) != result:
        raise RuntimeError('Hybrid returned an inconsistent solution or budget')
    if f.prefix.digest() != g.prefix.digest():
        raise RuntimeError(f'Search paths differ before refinement for {task}')
    de = Instance(family, instance)
    np.random.seed(seed)
    try:
        de_optimize(de, pop_size=POP, max_iter=ITERS)
    except StopBaseline:
        pass
    if de.evals != BUDGET:
        raise RuntimeError('DE baseline did not exhaust budget')
    return dict(function=family, instance=instance, seed=seed, dim=DIM,
                de_evals=de.evals, de_error=de.best,
                baseline_evals=f.evals, hybrid_evals=g.evals, shared_prefix=PREFIX,
                baseline_error=f.best, hybrid_error=result, delta=result-f.best)


def write_csv(path, rows):
    with path.open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def summarize(rows):
    groups = defaultdict(list)
    for r in rows:
        groups[r['function'],r['instance']].append(r)
    summary = []
    for (family, instance), block in groups.items():
        delta = [r['delta'] for r in block]
        summary.append(dict(function=family, instance=instance,
                            wins=sum(d<0 for d in delta), ties=delta.count(0),
                            losses=sum(d>0 for d in delta),
                            wins_vs_de=sum(r['hybrid_error'] < r['de_error'] for r in block),
                            ties_vs_de=sum(r['hybrid_error'] == r['de_error'] for r in block),
                            de_median=median(r['de_error'] for r in block),
                            baseline_median=median(r['baseline_error'] for r in block),
                            hybrid_median=median(r['hybrid_error'] for r in block),
                            paired_delta_median=median(delta)))
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--workers', type=int, default=1)
    parser.add_argument('--output', type=Path, default=Path(__file__).resolve().parent)
    args = parser.parse_args()
    tasks = itertools.product(FAMILIES, INSTANCES, SEEDS)
    with Pool(args.workers) as pool:
        rows = pool.map(run_one, tasks)
    args.output.mkdir(parents=True,exist_ok=True)
    write_csv(args.output/'hybrid_holdout.csv', rows)
    summary = summarize(rows)
    write_csv(args.output/'hybrid_holdout_summary.csv', summary)
    for row in summary:
        print(row)


def hybrid_solve(instance, seed):
    from wsoa_hybrid import minimize
    result = minimize(instance, budget=BUDGET, seed=seed, pop_size=POP, max_iter=ITERS)
    if (result.n_evals, result.global_evals, result.polish_evals) != (BUDGET, PREFIX, BUDGET-PREFIX):
        raise RuntimeError('Unexpected allocation between search and refinement')
    return result.position, result.fitness


if __name__ == '__main__':
    main()
