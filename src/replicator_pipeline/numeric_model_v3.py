"""Multi-start least-squares fitting of a replicator trajectory."""

from pathlib import Path

import numpy as np
from scipy.optimize import least_squares

from src.parsers import data_saver
from src.replicator_pipeline.numeric_model_v2 import (
    INVALID_RESIDUAL,
    IntegrationError,
    extract_fitted_params,
    residuals_function_v2,
    simulate_model,
)


class FitFailed(RuntimeError):
    """None of the requested restarts produced a usable fit."""


def fit_competition_model_multiple_restarts(
    years, senses, total_sum, model_type="replicator", source="OED", optimizer="lsq",
    lambda_l2=0.01, optimize_y0=True, zero_diagonal=True, relative_error=False,
    n_restarts=10, save=True, criterium="threshold", threshold="0", dev_data_size=0,
    *, seed=None, solver="LSODA", output_dir="output/oed_robust", plot=True,
):
    if optimizer != "lsq":
        raise ValueError("Only optimizer='lsq' is supported")
    if n_restarts < 1 or not np.isfinite(lambda_l2) or lambda_l2 < 0:
        raise ValueError("Expected at least one restart and finite, non-negative L2 regularization")

    names = list(senses)
    years = np.asarray(years, dtype=float)
    populations = np.asarray([senses[name]["y"] for name in names], dtype=float)
    n = len(names)
    if (n < 2 or years.ndim != 1 or populations.shape != (n, len(years))
            or not np.isfinite(populations).all() or not np.isfinite(years).all()
            or np.any(np.diff(years) <= 0) or not 0 <= dev_data_size <= len(years) - 2):
        raise ValueError("Expected finite trajectories on a common, increasing time grid")

    train_size = len(years) - dev_data_size
    years_train = years[:train_size]
    populations_train = populations[:, :train_size]
    if n > 3:
        lambda_l2 = 0.05

    payoff_count = n * (n - 1) if zero_diagonal else n * n
    initial_bound = 50 if model_type == "replicator" else np.inf
    upper = np.array([10.0] * payoff_count + ([initial_bound] * n if optimize_y0 else []))
    rng = np.random.default_rng(seed)
    best = None
    for restart in range(1, n_restarts + 1):
        initial = rng.uniform(-2, 2, payoff_count)
        if optimize_y0:
            y0 = np.maximum(populations_train[:, 0] * (1 + rng.normal(0, .1, n)), 1e-12)
            initial_y0 = np.log(y0 / y0.sum()) if model_type == "replicator" else y0 / y0.sum()
            initial = np.concatenate((initial, initial_y0))

        try:
            result = least_squares(
                residuals_function_v2, initial, method="trf", bounds=(-upper, upper),
                args=(years_train, populations_train, model_type, lambda_l2, optimize_y0,
                      zero_diagonal, relative_error, solver),
                max_nfev=200,
            )
            if result.status < 0 or not np.isfinite(result.cost) or np.all(result.fun == INVALID_RESIDUAL):
                raise FitFailed(f"No valid residual at optimizer exit (status {result.status})")

            # Status 0 can still provide a usable fit when the evaluation budget is exhausted.
            print(f"{source} | Restart {restart}/{n_restarts} | Cost {result.cost:.6g} "
                  f"| Evaluations {result.nfev} | Status {result.status}", flush=True)
            if best is not None and result.cost >= best[0]:
                continue
            A, y0 = extract_fitted_params(result, n, optimize_y0, zero_diagonal)
            if not optimize_y0:
                y0 = populations_train[:, 0]
            elif model_type != "replicator":
                y0 = np.maximum(result.x[payoff_count:], 1e-10)
            fitted = simulate_model(years_train, y0, A, model_type, solver=solver)
            best = (result.cost, restart, A, y0, fitted)
        except (RuntimeError, ValueError, FloatingPointError, np.linalg.LinAlgError) as error:
            print(f"{source} | Restart {restart}/{n_restarts} failed ({type(error).__name__}): "
                  f"{error}", flush=True)

    if best is None:
        raise FitFailed(f"{source}: all {n_restarts} restarts failed using {solver}")

    cost, best_restart, A, y0, fitted = best
    train_rmse = float(np.sqrt(np.mean((populations_train.T - fitted) ** 2)))
    print(f"{source} | Best restart {best_restart}/{n_restarts} | Cost {cost:.6g} "
          f"| Training RMSE {train_rmse:.6g}", flush=True)

    if dev_data_size:
        try:
            dev_prediction = simulate_model(years, y0, A, model_type, solver=solver)[train_size:]
            dev_rmse = np.sqrt(np.mean((populations[:, train_size:].T - dev_prediction) ** 2))
            print(f"{source} | Development RMSE {dev_rmse:.6g}", flush=True)
        except IntegrationError as error:
            print(f"{source} | Development forecast failed: {error}", flush=True)

    # Use one configuration directory for the batch, including any BDF retries.
    full_model_type = (f"{model_type}_multi-restart-{n_restarts}_L2-{lambda_l2}"
                       f"_zd-{zero_diagonal}_re-{relative_error}_LSODA-BDF_{criterium}-{threshold}")
    save_path = Path(output_dir) / full_model_type
    if save:
        data_saver.save_lemma(
            A, train_rmse, y0, senses, years, n, populations, total_sum, names, source,
            optimizer, full_model_type, lambda_l2, optimize_y0, zero_diagonal, relative_error,
            n_restarts, save_path, best_restart, n_restarts,
            extra_meta={"integration_solver": "LSODA with BDF fallback" if solver == "LSODA" else solver,
                        "seed": seed},
        )

    if plot:
        from src.visualization import replicator_plotter

        horizon = years_train[-1] + 200
        t_dense = np.linspace(years_train[0], horizon, int((horizon - years_train[0]) * 5))
        try:
            output_dense = simulate_model(t_dense, y0, A, model_type, solver=solver)
        except IntegrationError as error:
            print(f"{source} | Plot forecast failed: {error}", flush=True)
            return
        replicator_plotter.pretty_plot_compound(
            A, train_rmse, senses, years, n, populations, total_sum, t_dense, output_dense,
            names, source, optimizer, full_model_type, save_path, best_restart, n_restarts,
            save=save, dev_size=dev_data_size,
        )
