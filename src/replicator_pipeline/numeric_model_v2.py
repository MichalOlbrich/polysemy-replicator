from pathlib import Path

import numpy as np

from scipy.integrate import solve_ivp
from scipy.optimize import least_squares

from src.replicator_pipeline import diff_equations
from src.parsers import data_saver


# =========================================================
# HELPERS
# =========================================================

def softmax(z):
    z = np.asarray(z, dtype=float)
    z = z - np.max(z)
    e = np.exp(z)
    return e / np.sum(e)


def build_A_from_params(params_A, N, zero_diagonal=True):
    """
    Reconstruct NxN interaction matrix.

    If zero_diagonal=True, diagonal is fixed to zero and
    only off-diagonal elements are optimized.
    """

    A = np.zeros((N, N))

    idx = 0

    for i in range(N):
        for j in range(N):
            if zero_diagonal and i == j:
                continue

            A[i, j] = params_A[idx]
            idx += 1

    return A


# =========================================================
# SIMULATION
# =========================================================


class IntegrationError(RuntimeError):
    """The integrator could not produce a complete, finite trajectory."""


def simulate_model(years, y0, A, model_type, solver="LSODA"):
    years = np.asarray(years, dtype=float)
    y0 = np.asarray(y0, dtype=float)
    A = np.asarray(A, dtype=float)
    if (years.ndim != 1 or years.size < 2 or not np.isfinite(years).all()
            or np.any(np.diff(years) <= 0)):
        raise ValueError("Years must be finite and strictly increasing, with at least two points")
    if not np.isfinite(y0).all() or not np.isfinite(A).all():
        raise ValueError("Initial conditions and coefficients must be finite")

    simplex = (model_type == "replicator" and np.all(y0 >= 0)
               and abs(y0.sum() - 1) <= 1e-10)
    if simplex:
        y0 = y0 / y0.sum()
    times = years - years[0]
    params = A.ravel()
    failures = []
    for method in (("LSODA", "BDF") if solver == "LSODA" else (solver,)):
        evaluations = 0

        def rhs(t, y):
            nonlocal evaluations
            evaluations += 1
            if evaluations > 20000:
                raise IntegrationError("RHS evaluation budget exceeded")
            if not np.isfinite(y).all() or np.any(np.abs(y) > 1e6):
                raise IntegrationError("Invalid or divergent integration state")
            if simplex:
                # Identical to the replicator equation on the simplex. Extending
                # it this way prevents round-off in total mass from growing.
                fitness = A @ y
                return y * (fitness - (y @ fitness) / y.sum())
            return diff_equations.diff_equation(y, t, params, model_type)

        try:
            options = {"min_step": 1e-12} if method == "LSODA" else {}
            result = solve_ivp(
                rhs, (0, times[-1]), y0, t_eval=times, method=method,
                rtol=1e-6, atol=1e-9, max_step=1.0, **options,
            )
            if not result.success:
                raise IntegrationError(result.message)
            if result.y.shape != (y0.size, times.size) or not np.isfinite(result.y).all():
                raise IntegrationError("Incomplete or non-finite trajectory")
            prediction = result.y.T
            if simplex:
                if prediction.min() < -1e-7:
                    raise IntegrationError("Negative frequency outside solver tolerance")
                prediction = np.maximum(prediction, 0)
                prediction /= prediction.sum(axis=1, keepdims=True)
            return prediction
        except (IntegrationError, FloatingPointError, np.linalg.LinAlgError) as error:
            failures.append(f"{method}: {error}")
    raise IntegrationError("; ".join(failures))


# =========================================================
# PARAMETER EXTRACTION
# =========================================================

def extract_fitted_params(result, N, optimize_y0=True, zero_diagonal=True, ):
    num_A_params = (N * (N - 1) if zero_diagonal else N * N)

    A = build_A_from_params(result.x[:num_A_params], N, zero_diagonal=zero_diagonal, )

    if optimize_y0:
        z0 = result.x[num_A_params:
                      num_A_params + N]

        y0 = softmax(z0)

    else:
        y0 = None

    return A, y0


# =========================================================
# RESIDUALS
# =========================================================
INVALID_RESIDUAL = 1e6


def residuals_function_v2(params, years, populations, model_type, lambda_l2=0.01, optimize_y0=True, zero_diagonal=True,
        relative_error=True, solver="LSODA"):
    N = len(populations)
    data = np.asarray(populations).T

    num_A_params = (N * (N - 1) if zero_diagonal else N * N)
    params_A = params[:num_A_params]

    # --- stability clamp (IMPORTANT)
    params_A = np.clip(params_A, -10, 10)

    A = build_A_from_params(params_A, N, zero_diagonal=zero_diagonal)

    # --- initial condition
    if optimize_y0:
        z0 = params[num_A_params:num_A_params + N]

        if model_type == "replicator":
            z0 = np.clip(z0, -50, 50)  # stabilizace softmaxu
            y0 = softmax(z0)
        else:
            y0 = np.maximum(z0, 1e-10)
    else:
        y0 = np.array([pop[0] for pop in populations], dtype=float)

    # --- simulation (hard safety)
    try:
        pred = simulate_model(years, y0, A, model_type, solver=solver)
    except IntegrationError:
        return np.full(data.size + A.size, INVALID_RESIDUAL)

    # --- residuals
    if relative_error:
        denom = data + 1e-8
        data_residuals = (pred - data) / denom
    else:
        data_residuals = pred - data

    data_residuals = np.ravel(data_residuals)

    # --- L2 stabilizace
    l2_residuals = np.sqrt(lambda_l2) * A.ravel()
    out = np.concatenate([data_residuals, l2_residuals])

    # FINAL GUARD (kritické)
    if not np.all(np.isfinite(out)):
        return np.full_like(out, INVALID_RESIDUAL)

    return out


# =========================================================
# MAIN FIT FUNCTION
# =========================================================

from scipy.optimize import least_squares
import numpy as np


def fit_competition_model_multiple_restarts(years, senses, total_sum, model_type="replicator", source="OED",
        optimizer="lsq", lambda_l2=0.01, optimize_y0=True, zero_diagonal=True, relative_error=False, n_restarts=10,
        save=True, criterium="threshold", threshold="0"):
    from src.visualization import replicator_plotter

    if optimizer != "lsq":
        raise ValueError("Only optimizer='lsq' is supported")

    names = list(senses.keys())
    populations = [senses[name]["y"] for name in names]

    N = len(populations)
    num_A_params = (N * (N - 1) if zero_diagonal else N * N)

    best_result = None
    best_cost = np.inf
    best_restart = 0
    total_restarts = n_restarts
    max_init_val = 2
    if N > 3:
        lambda_l2 = 0.05

    for restart in range(n_restarts):
        # --- adaptive init
        # if restart > 9 and best_cost < 1:
        #     total_restarts = 10
        #     break
        # elif restart > 9 and best_cost > 1:
        #     max_init_val = 4
        params_A0 = np.random.uniform(-max_init_val, max_init_val, size=num_A_params)
        params0 = params_A0

        if optimize_y0:
            y0 = np.array([pop[0] for pop in populations])
            y0_init = y0 * (1 + np.random.normal(0, 0.1, N))
            y0_init = np.clip(y0_init, 1e-12, None)
            y0_init = y0_init / np.sum(y0_init)
            params0 = np.concatenate([params0, y0_init])

        # --- SAFE optimization
        try:
            result = least_squares(residuals_function_v2, params0, method="trf",
                                   args=(years, populations, model_type, lambda_l2, optimize_y0, zero_diagonal,
                                         relative_error), max_nfev=200  # IMPORTANT: prevents explosion
                                   )

            cost = result.cost

        except ValueError:
            # fallback: skip this restart
            continue

        except Exception:
            continue

        print(restart, cost, result.nfev, result.status)

        if cost < best_cost:
            best_cost = cost
            best_result = result
            best_restart = restart + 1

    print("---Best params---")
    print(best_restart, best_result.cost, best_result.nfev, best_result.status)

    A_fit, y0_fit = extract_fitted_params(best_result, N, optimize_y0, zero_diagonal, )
    # print(A_fit)
    if y0_fit is None:
        y0_fit = np.array([pop[0] for pop in populations])

    # t_dense = np.linspace(years[0], years[-1], 1000, )
    future_years = 200
    total_years = years[-1] - years[0] + future_years
    t_dense = np.linspace(years[0], years[-1] + future_years, total_years * 5)

    output_dense = simulate_model(t_dense, y0_fit, A_fit, model_type, )

    full_model_type = f"{model_type}_multi-restart-{n_restarts}_L2-{lambda_l2}_zd-{zero_diagonal}_re-{relative_error}_LSODA_{criterium}-{threshold}"
    save_path = f"output/oed/{full_model_type}"
    Path(save_path).mkdir(parents=True, exist_ok=True)

    replicator_plotter.pretty_plot_compound(A_fit, best_result.cost, senses, years, N, populations, total_sum, t_dense,
                                            output_dense, names, source, optimizer, full_model_type, save_path,
                                            best_restart, total_restarts, save=save)

    if save:
        data_saver.save_lemma(A_fit, best_result.cost, y0_fit, senses, years, N, populations, total_sum, names, source,
                              optimizer, full_model_type, lambda_l2, optimize_y0, zero_diagonal, relative_error,
                              n_restarts, save_path, best_restart, total_restarts)
