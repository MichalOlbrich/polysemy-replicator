import matplotlib.pyplot as plt
import numpy as np
import scipy.optimize
from scipy.integrate import odeint


def basic_competitive_model_with_capacities(x, r, K, A):
    """
    Competitive Lotka–Volterra with carrying capacities (logistic terms)
    dx_i = r_i * x_i * (1 - (x_i + Σ_j A[i,j] * x_j) / K_i)
    """
    N = len(x)
    dxdt = np.empty_like(x)
    for i in range(N):
        interaction = np.dot(A[i], x)
        dxdt[i] = r[i] * x[i] * (1 - (x[i] + interaction) / K[i])
    return dxdt


def basic_competitive_model_without_capacities(x, r, A):
    """
    Competitive Lotka–Volterra WITHOUT carrying capacities
    dx_i = r_i * x_i - x_i * Σ_j A[i,j] * x_j
    dx2dt = r2*x2 * (1 - (x2 + x1 * alfa21))
    """
    N = len(x)
    dxdt = np.empty_like(x)
    for i in range(N):
        interaction = np.dot(A[i], x)
        dxdt[i] = r[i] * x[i] - x[i] * interaction
    return dxdt


def andreas_competitive_model_without_capacities(x, r, A):
    """
    Competitive Lotka–Volterra WITHOUT carrying capacities
     dx1dt = r1 * x1 * (1 - x1 - x2) + alfa12 * x1 * x2
    """
    N = len(x)
    dxdt = np.empty_like(x)
    total = np.sum(x)
    for i in range(N):
        interaction = np.dot(A[i], x)
        dxdt[i] = r[i] * x[i] * (1 - total) + x[i] * interaction
    return dxdt


def basic_global_density_with_pairwise(x, r, A):
    """
    x : array-like, shape (N,)
    r : array-like, shape (N,)
    A : array-like, shape (N,N) with A[i,j] = effect of species j on i

    Returns dxdt of shape (N,)
    Model: dx_i = r_i * x_i * (1 - sum_j x_j) + x_i * sum_j (A[i,j] * x_j)
    """
    x = np.asarray(x, dtype=float)
    r = np.asarray(r, dtype=float)
    A = np.asarray(A, dtype=float)

    total = x.sum()  # scalar: sum_j x_j
    logistic_term = r * x * (1.0 - total)  # elementwise, shape (N,)

    # interaction_term[i] = x_i * (sum_j A[i,j] * x_j)
    # compute v = A @ x  => v[i] = sum_j A[i,j] * x_j
    v = A.dot(x)
    interaction_term = x * v

    dxdt = logistic_term + interaction_term
    return dxdt


def replicator_model(x, A):
    """
    Replicator dynamics
    dx_i = x_i * ((A @ x)_i - x.T @ A @ x)

    Parameters
    ----------
    x : array-like, shape (N,)
        Species/strategy frequencies.
    A : array-like, shape (N, N)
        Interaction/payoff matrix.

    Returns
    -------
    dxdt : ndarray, shape (N,)
    """
    x = np.asarray(x, dtype=float)
    A = np.asarray(A, dtype=float)

    fitness = A.dot(x)  # (Ax)_i
    mean_fitness = x.dot(fitness)  # x^T A x

    dxdt = x * (fitness - mean_fitness)

    return dxdt


def diff_equation(variables, t, params, model_type):
    x = np.asarray(variables)
    N = len(x)

    if model_type == "global_density_pairwise":
        # params layout: r (N), alpha_matrix (N*N)
        r = np.asarray(params[0:N])
        alpha_matrix = np.asarray(params[N:N + N * N])
        A = alpha_matrix.reshape((N, N))
        return andreas_competitive_model_without_capacities(x, r,
                                                            A)  # return basic_global_density_with_pairwise(x, r, A)
    if model_type == "basic_with_K":
        # params layout: r (N), K (N), A (N*N)
        r = params[0:N]
        K = params[N:2 * N]
        alpha_matrix = params[2 * N:2 * N + N * N]
        A = alpha_matrix.reshape((N, N))

        return basic_competitive_model_with_capacities(x, r, K, A)

    elif model_type == "basic_without_K":
        # params layout: r (N), A (N*N)
        r = params[0:N]
        alpha_matrix = params[N:N + N * N]
        A = alpha_matrix.reshape((N, N))

        return basic_competitive_model_without_capacities(x, r, A)

    elif model_type == "replicator":
        # params layout: A (N*N)
        alpha_matrix = np.asarray(params[:N * N])
        A = alpha_matrix.reshape((N, N))

        return replicator_model(x, A)

    else:
        raise ValueError(f"Unknown model_type: {model_type}")
