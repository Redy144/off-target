"""Pomiar jakości prognozy dostępnej w ustalonym czasie ściennym."""

from time import perf_counter

import numpy as np

from . import da
from .var3d import three_d_var


def timed_forecasts(method, model, obs, kind, index, budgets, rng):
    """Jedno wykonanie metody i pomiary na wspólnych progach czasowych.

    Wliczamy przygotowanie tła, symulacje, estymację i wyznaczenie prognozy.
    Wynik staje się dostępny dopiero po zakończeniu tych operacji.
    """
    snapshots = {}
    start = perf_counter()

    def record(result, calls):
        elapsed = perf_counter() - start
        for limit in budgets:
            if elapsed <= limit:
                snapshots[limit] = {**result, "calls": calls, "seconds": elapsed}
        return elapsed

    if method == "3D-Var":
        result = three_d_var(model, obs, kind, index)
        record(result, result["calls"])
    elif method == "4D-Var":
        def checkpoint(best, calls):
            if record(best, calls) > max(budgets):
                raise da.BudgetExhausted
        da.fourdvar(model, obs, kind, index, np.inf, on_evaluation=checkpoint)
    elif method == "ABC":
        distances, masses, thetas = [], [], []
        while perf_counter() - start < max(budgets):
            theta = da.sample_prior(1, rng)[0]
            run = da.forward_run(model, theta)
            residual = da.residuals(run["mass"], run["field"], obs, kind, index)
            distances.append(np.mean(residual**2))
            masses.append(run["mass"])
            thetas.append(theta)
            n = len(distances)
            keep = np.argsort(distances)[:da.accepted_count(n)]
            estimate = {"mass": np.mean([masses[j] for j in keep], axis=0),
                        "theta": np.mean([thetas[j] for j in keep], axis=0)}
            record(estimate, n)
    else:
        raise ValueError(f"Nieznana metoda: {method}")
    return snapshots
