"""Local Wald uncertainty for saved replicator fits on the simplex."""

import numpy as np
from scipy.integrate import solve_ivp
from scipy.linalg import helmert
from scipy.stats import t

from src.replicator_pipeline.diff_equations import replicator_model


def simulate_with_sensitivities(years, A, y0, free_entries, initial_basis):
    """Integrate the trajectory and its derivatives with respect to A and y0."""
    n = len(y0)
    rows, cols = free_entries
    initial = np.column_stack((np.zeros((n, len(rows))), initial_basis))
    identity = np.eye(n)

    def rhs(_, state):
        x = state[:n]
        sensitivities = state[n:].reshape(initial.shape)
        fitness = A @ x
        state_jacobian = np.diag(fitness - x @ fitness)
        state_jacobian += x[:, None] * (A - (fitness + A.T @ x)[None, :])
        derivatives = state_jacobian @ sensitivities
        # d f / d A_ij = x_j * x * (e_i - x_i).
        derivatives[:, :len(rows)] += (
            x[:, None] * (identity[:, rows] - x[rows]) * x[cols]
        )
        return np.concatenate((replicator_model(x, A), derivatives.ravel()))

    solution = solve_ivp(
        rhs, (years[0], years[-1]), np.concatenate((y0, initial.ravel())),
        t_eval=years, method="LSODA", rtol=1e-9, atol=1e-12,
    )
    if not solution.success or not np.isfinite(solution.y).all():
        raise RuntimeError(f"Sensitivity integration failed: {solution.message}")
    return solution.y[:n].T, solution.y[n:].T.reshape(len(years), *initial.shape)


def estimate_uncertainty(data, confidence=0.95, rcond=1e-8):
    """Compute marginal intervals using unpenalized local data information.

    The fits are L2-regularized and rounded in the JSON. The intervals are
    centered at those estimates, with no correction for regularization bias
    or multiple comparisons. The residual variance assumes independent,
    homoskedastic errors in the simplex contrasts.
    """
    meta = data["meta"]
    if meta["model_type"].split("_", 1)[0] != "replicator" or meta["relative_error"]:
        raise ValueError("Expected a replicator fit with absolute residuals")
    A = np.asarray(data["A"], dtype=float)
    years = np.asarray(data["years"], dtype=float)
    observed = np.asarray(data["observed"], dtype=float).T
    y0 = np.asarray(data["y0_fit"], dtype=float)
    n = meta["num_species"]
    if (n < 2 or A.shape != (n, n) or y0.shape != (n,) or years.ndim != 1
            or observed.shape != (years.size, n) or years.size < 2
            or np.any(np.diff(years) <= 0)):
        raise ValueError("Inconsistent trajectory or parameter dimensions")
    if not all(np.isfinite(values).all() for values in (A, years, observed, y0)):
        raise ValueError("Non-finite input")
    if np.any(y0 < 0) or abs(y0.sum() - 1) > (n + 1) * 5e-5:
        raise ValueError("Initial proportions must sum to one within JSON rounding")
    if np.any(np.abs(A) >= 10):
        raise ValueError("Fit is at or beyond the optimizer's payoff clamp")

    y0 = y0 / y0.sum()
    contrasts = helmert(n)
    initial_basis = contrasts.T if meta["optimize_y0"] else np.empty((n, 0))
    free_entries = np.where(~np.eye(n, dtype=bool) if meta["zero_diagonal"]
                            else np.ones((n, n), dtype=bool))
    predictions, sensitivities = simulate_with_sensitivities(
        years, A, y0, free_entries, initial_basis,
    )

    # Each time point contributes n - 1 independent simplex coordinates.
    residuals = ((predictions - observed) @ contrasts.T).ravel()
    jacobian = (contrasts @ sensitivities).reshape(len(residuals), -1)
    _, singular_values, vectors = np.linalg.svd(
        jacobian, full_matrices=jacobian.shape[0] < jacobian.shape[1],
    )
    rank = int(np.count_nonzero(singular_values > rcond * singular_values[0]))
    df = len(residuals) - rank
    rss = float(residuals @ residuals)
    variance = rss / df if df > 0 else None

    # Transform the simplex coordinates back to the stored initial proportions.
    payoff_count = len(free_entries[0])
    transform = np.zeros((payoff_count + n, jacobian.shape[1]))
    transform[:payoff_count, :payoff_count] = np.eye(payoff_count)
    transform[payoff_count:, payoff_count:] = initial_basis
    fixed = ~np.any(transform, axis=1)
    identifiable = np.linalg.norm(transform @ vectors[rank:].T, axis=1) <= rcond

    covariance = None
    critical = None
    if variance is not None and variance > 0:
        scaled = (transform @ vectors[:rank].T) / singular_values[:rank]
        covariance = variance * (scaled @ scaled.T)
        critical = t.ppf((1 + confidence) / 2, df)

    estimates = np.concatenate((A[free_entries], y0))
    statistics = []
    for index, estimate in enumerate(estimates):
        result = {"status": "unavailable", "estimate": float(estimate),
                  "standard_error": None, "confidence_interval": None, "p_value": None,
                  "sign": None}
        if fixed[index]:
            result["status"] = "fixed"
        elif not identifiable[index]:
            result["status"] = "unidentifiable"
        elif covariance is not None:
            se = float(np.sqrt(covariance[index, index]))
            half_width = critical * se
            lower, upper = float(estimate - half_width), float(estimate + half_width)
            result.update(
                status="estimated", standard_error=se,
                confidence_interval=[lower, upper],
                p_value=float(2 * t.sf(abs(estimate / se), df)) if se > 0 else None,
                sign=1 if lower > 0 else -1 if upper < 0 else None,
            )
        statistics.append(result)

    payoffs = [[None for _ in range(n)] for _ in range(n)]
    for (row, col), result in zip(zip(*free_entries), statistics[:payoff_count]):
        payoffs[row][col] = result

    return {
        "status": "ok" if covariance is not None else "unavailable",
        "method": "local_wald_data_jacobian",
        "confidence_level": confidence,
        "rank_tolerance": rcond,
        "jacobian_rank": rank,
        "parameter_count": jacobian.shape[1],
        "residual_count": len(residuals),
        "residual_df": df,
        "residual_sum_of_squares": rss,
        "residual_variance": variance,
        "recomputed_rmse": float(np.sqrt(np.mean((predictions - observed) ** 2))),
        "initial_proportions_on_boundary": bool(np.any(y0 == 0)),
        "payoff_parameters": payoffs,
        "initial_proportions": statistics[payoff_count:],
    }
