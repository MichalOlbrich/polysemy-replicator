"""Headless multi-start fitting using the existing replicator residuals."""
import numpy as np
from scipy.optimize import least_squares
from src.replicator_pipeline.numeric_model_v2 import (
    residuals_function_v2, extract_fitted_params, simulate_model,
)


def fit_trajectory(years, observed, rng, n_restarts=10, lambda_l2=0.01,
                   optimize_y0=True, zero_diagonal=True, relative_error=False,
                   max_nfev=200):
    n = len(observed)
    effective_l2 = 0.05 if n > 3 else lambda_l2
    count = n * (n - 1) if zero_diagonal else n * n
    best = None
    diagnostics = []
    for restart in range(n_restarts):
        initial = rng.uniform(-2, 2, count)
        if optimize_y0:
            y0 = np.maximum(observed[:, 0] * (1 + rng.normal(0, 0.1, n)), 1e-12)
            # The existing residual function expects softmax logits.
            initial = np.concatenate([initial, np.log(y0 / y0.sum())])
        try:
            result = least_squares(
                residuals_function_v2, initial, method="trf",
                args=(years, observed, "replicator", effective_l2,
                      optimize_y0, zero_diagonal, relative_error),
                max_nfev=max_nfev,
            )
            diagnostic = {"restart": restart + 1, "status": int(result.status),
                          "cost": float(result.cost), "nfev": int(result.nfev),
                          "success": bool(result.success)}
            diagnostics.append(diagnostic)
            if not result.success or not np.isfinite(result.cost):
                continue
            A, y0 = extract_fitted_params(result, n, optimize_y0, zero_diagonal)
            if y0 is None:
                y0 = observed[:, 0].copy()
            # Residual evaluation clips A to [-10,10]; save the effective matrix.
            A = np.clip(A, -10, 10)
            prediction = simulate_model(years, y0, A, "replicator")
            if not np.isfinite(prediction).all():
                raise ValueError("Non-finite fitted trajectory")
            if best is None or result.cost < best["optimization_cost"]:
                best = {"A": A.tolist(), "y0_fit": y0.tolist(),
                        "train_rmse": float(np.sqrt(np.mean((prediction.T - observed) ** 2))),
                        "optimization_cost": float(result.cost), "best_restart": restart + 1,
                        "lambda_l2": effective_l2}
        except (ValueError, RuntimeError, FloatingPointError) as exc:
            diagnostics.append({"restart": restart + 1, "error": str(exc)})
    if best is None:
        return {"success": False, "restarts": diagnostics}
    return {"success": True, **best, "restarts": diagnostics}
