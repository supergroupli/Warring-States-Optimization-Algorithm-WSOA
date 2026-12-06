"""WSOA for box-constrained minimization with a fixed evaluation budget.

The population stage uses the existing seven-state optimizer. A configurable
fraction of the budget is reserved for coordinate search around its best point.
"""
from dataclasses import dataclass
from numbers import Integral, Real

import numpy as np

from warring_states_algorithm import WarringStatesOptimizationAlgorithm

__all__ = ["HybridResult", "minimize"]


@dataclass
class HybridResult:
    """Solution and cumulative minimum after each objective evaluation."""

    position: np.ndarray
    fitness: float
    n_evals: int
    global_evals: int
    polish_evals: int
    history: np.ndarray


def _integer(name, value, minimum):
    if (isinstance(value, (bool, np.bool_)) or not isinstance(value, Integral)
            or value < minimum):
        raise ValueError(f"{name} must be an integer >= {minimum}")
    return int(value)


def _bound(value, dim):
    raw = np.asarray(value)
    if raw.dtype.kind not in "iuf" or raw.shape not in ((), (dim,)):
        raise ValueError("bounds must be real scalars or vectors of length dim")
    return np.broadcast_to(raw, (dim,)).astype(float, copy=True)


class _PhaseComplete(Exception):
    """Unwind the population stage before it exceeds its evaluation quota."""


class _Ledger:
    def __init__(self, objective, budget):
        self.dim = _integer("objective.dim", objective.dim, 1)
        self.lb = _bound(objective.lb, self.dim)
        self.ub = _bound(objective.ub, self.dim)
        if not (np.all(np.isfinite(self.lb)) and np.all(np.isfinite(self.ub))
                and np.all(self.lb < self.ub)):
            raise ValueError("bounds must be finite and strictly ordered")
        self.callback = objective.evaluate
        self.history = np.empty(budget, dtype=float)
        self.limit = budget
        self.n = 0
        self.best = np.inf
        self.point = None

    def evaluate(self, x):
        if self.n == self.limit:
            raise _PhaseComplete
        # Ensure feasibility even at a reflected boundary with roundoff.
        x = np.clip(x, self.lb, self.ub)
        value = np.asarray(self.callback(x.copy()))
        if value.shape != () or value.dtype.kind not in "iuf":
            raise ValueError("objective.evaluate must return a finite real scalar")
        value = float(value)
        if not np.isfinite(value):
            raise ValueError("objective.evaluate returned a nonfinite value")
        if value < self.best:
            self.point, self.best = x.copy(), value
        self.history[self.n] = self.best
        self.n += 1
        return value


def _polish(ledger):
    step = 0.02 * (ledger.ub - ledger.lb)
    while ledger.n < ledger.limit:
        sweep_best = ledger.best
        for k in range(ledger.dim):
            center = ledger.point
            for sign in (1, -1):
                x = center.copy()
                x[k] += sign * step[k]
                ledger.evaluate(x)
                if ledger.n == ledger.limit:
                    return
        if ledger.best == sweep_best:
            step *= 0.5


def minimize(objective, *, budget, seed=None, pop_size=70, max_iter=None,
             polish_fraction=0.25):
    """Minimize a deterministic real-valued objective within a finite box.

    Supply an object with integer `dim`, scalar or per-coordinate `lb` and
    `ub`, and a method `evaluate(x)` accepting a 1-D NumPy array. Each call
    must return a finite real scalar. Objective errors propagate to the caller.

    A successful call spends exactly `budget` objective evaluations and stores
    one best-so-far value per evaluation. The final floor(budget *
    polish_fraction) evaluations perform coordinate search. With a zero
    fraction the entire budget goes to WSOA. Initialization counts toward the
    population budget, so a tiny budget can end before all seven states form.

    The population horizon `max_iter` defaults to ceil(budget / pop_size).
    If a run finishes before its evaluation quota, a fresh WSOA population
    starts and the overall incumbent is retained. Use pop_size=70 and
    max_iter=90 to reproduce the published 6,000-evaluation pilot settings.

    The underlying optimizer uses NumPy's process-global legacy RNG. For
    serial use its state is saved, seeded for the run, and always restored.
    Use separate processes for concurrent runs. An omitted seed uses entropy.
    """
    budget = _integer("budget", budget, 1)
    pop_size = _integer("pop_size", pop_size, 7)
    max_iter = ((budget + pop_size - 1) // pop_size if max_iter is None
                else _integer("max_iter", max_iter, 1))
    if (isinstance(polish_fraction, (bool, np.bool_))
            or not isinstance(polish_fraction, Real)
            or not 0 <= polish_fraction < 1):
        raise ValueError("polish_fraction must be in [0, 1)")
    if seed is not None:
        seed = _integer("seed", seed, 0)
        if seed >= 2**32:
            raise ValueError("seed must be less than 2**32")
    ledger = _Ledger(objective, budget)
    global_evals = max(1, budget - int(budget * polish_fraction))
    ledger.limit = global_evals
    rng_state = np.random.get_state()
    try:
        np.random.seed(seed)
        while ledger.n < global_evals:
            optimizer = WarringStatesOptimizationAlgorithm(
                pop_size=pop_size, max_iter=max_iter, verbose=False)
            try:
                optimizer.optimize(ledger)
            except _PhaseComplete:
                break
        ledger.limit = budget
        _polish(ledger)
    finally:
        np.random.set_state(rng_state)
    return HybridResult(ledger.point, ledger.best, ledger.n, global_evals,
                        ledger.n - global_evals, ledger.history)
