"""Perturb compositional trajectories without leaving the probability simplex."""
import numpy as np


def validate_trajectory(years, observed):
    years = np.asarray(years, dtype=float)
    observed = np.asarray(observed, dtype=float)
    if (years.ndim != 1 or len(years) < 2 or not np.isfinite(years).all()
            or not np.all(np.diff(years) > 0)):
        raise ValueError("Years must be finite, strictly increasing, with at least two points")
    if (observed.ndim != 2 or observed.shape[1] != len(years)
            or observed.shape[0] < 2 or not np.isfinite(observed).all()
            or np.any(observed < 0) or not np.allclose(observed.sum(axis=0), 1)):
        raise ValueError("Expected nonnegative species-by-time proportions summing to one")
    return years, observed


def perturb_trajectory(observed, rng, error_rate=0.062):
    """Randomly redistribute a fraction from each source sense at each time.

    Off-diagonal destinations have independent Dirichlet(1) weights. This is a
    sensitivity scenario, not a calibrated inverse model of labeling errors.
    For two senses the transfer is deterministic; accuracy alone supplies no
    stochastic variability in that case. Random transfer fractions U(0, 2e)
    give mean e and varying trajectories (e must be <= 0.5).
    """
    if not np.isfinite(error_rate) or not 0 <= error_rate <= 0.5:
        raise ValueError("error_rate must be between 0 and 0.5")
    observed = np.asarray(observed, dtype=float)
    n, times = observed.shape
    result = observed.copy()
    for t in range(times):
        for source in range(n):
            destinations = np.arange(n) != source
            moved = observed[source, t] * rng.uniform(0, 2 * error_rate)
            result[source, t] -= moved
            result[destinations, t] += moved * rng.dirichlet(np.ones(n - 1))
    return result
