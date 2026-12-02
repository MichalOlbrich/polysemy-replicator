from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.markers import MarkerStyle
from matplotlib.path import Path as MarkerPath
from matplotlib.transforms import Affine2D

from src.replicator_pipeline.numeric_model_v2 import simulate_model


def _simplex_coordinates(p):
    return np.stack((p[..., 1] + .5 * p[..., 2], np.sqrt(3) / 2 * p[..., 2]), axis=-1)


def plot_phase_portrait(A, model_type="replicator", resolution=5, trajectories=20, T=500, ax=None, names=None,
        lemma="lemma", save=False, *, show=True, background_colors=None, sense_markers=False):
    """
    Phase portrait of a 3-strategy replicator system.

    Parameters
    ----------
    A : (3,3) ndarray
        Payoff matrix.
    resolution : int
        Density of vector field.
    trajectories : int
        Number of random trajectories.
    T : float
        Simulation time.
    """

    assert A.shape == (3, 3)

    if ax is None:
        fig, ax = plt.subplots(figsize=(7, 6))

    sqrt3 = np.sqrt(3)
    # -------------------------------------------------------
    # draw simplex
    # -------------------------------------------------------
    triangle = np.array([[0, 0], [1, 0], [0.5, sqrt3 / 2], [0, 0]])
    ax.plot(triangle[:, 0], triangle[:, 1], color="black")

    label_positions = [(-.1, -.05), (.90, -.05), (.45, sqrt3 / 2 + .03)]
    for i, (position, marker) in enumerate(zip(label_positions, ("o", "s", "^"))):
        if sense_markers:
            ax.plot(*position, marker=marker, color=f"C{i}", ms=6, markeredgecolor="black",
                    markeredgewidth=.6, clip_on=False)
            ax.annotate(names[i], position, xytext=(8, 0), textcoords="offset points",
                        fontsize=14, va="center", annotation_clip=False)
        else:
            ax.text(*position, names[i], fontsize=14)

    # -------------------------------------------------------
    # vector field
    # -------------------------------------------------------
    X = []
    Y = []
    U = []
    V = []

    for i in range(resolution + 1):
        for j in range(resolution + 1 - i):
            x1 = i / resolution
            x2 = j / resolution
            x3 = 1 - x1 - x2

            y0 = np.array([x1, x2, x3])

            if np.min(y0) < 1e-8:
                continue

            f = A @ y0
            phi = y0 @ f
            dydt = y0 * (f - phi)

            p = _simplex_coordinates(y0)
            q = _simplex_coordinates(y0 + 0.02 * dydt)

            X.append(p[0])
            Y.append(p[1])
            U.append(q[0] - p[0])
            V.append(q[1] - p[1])

    ax.quiver(X, Y, U, V, angles="xy", scale_units="xy", scale=1, width=0.002, alpha=0.7)

    # -------------------------------------------------------
    # trajectories
    # -------------------------------------------------------
    rng = np.random.default_rng(42)

    for index in range(trajectories):
        y0 = rng.dirichlet(np.ones(3))

        t = np.linspace(0, T, max(2, int(T)))
        traj = simulate_model(t, y0, A, model_type=model_type)
        pts = _simplex_coordinates(traj)
        if background_colors:
            background_color = background_colors[index % len(background_colors)]
            ax.plot(*pts.T, color=background_color, lw=.7)
            ax.plot(*pts[0], "x", color=background_color, ms=3)
            fraction = .10 + .04 * (index % 5)
            _add_direction_arrows(ax, pts, (fraction,), size=12,
                                  linewidth=1, zorder=2.8)
            continue
        ax.plot(pts[:, 0], pts[:, 1], lw=1)

        ax.plot(pts[0, 0], pts[0, 1], "x", ms=4)  # assume it's startpoint
        # ax.plot(pts[-1, 0], pts[-1, 1], "^", ms=8,color="black")  # assume it's endpoint

        # arrows
        ax.plot(pts[:, 0], pts[:, 1], lw=1)

        n_arrows = 3
        indices = np.unique(np.linspace(min(20, len(pts) - 2),
                                        min(100, len(pts) - 2), n_arrows, dtype=int))

        for idx in indices:
            ax.annotate("", xy=pts[idx + 1], xytext=pts[idx],
                arrowprops=dict(arrowstyle="->", lw=1, mutation_scale=10, ), )
        # arrows end


    ax.set_aspect("equal")
    ax.set_xlim(-0.05, 1.05)
    ax.set_ylim(-0.05, sqrt3 / 2 + 0.05)
    ax.axis("off")

    if save:
        save_path = f"output/latex/{model_type}"
        Path(save_path).mkdir(parents=True, exist_ok=True)
        path = f"{save_path}/pictures/n-{3}"
        Path(path).mkdir(parents=True, exist_ok=True)
        path = f"{path}/n-{3}_{lemma}"

        ax.figure.savefig(f"{path}.pdf", dpi=300, bbox_inches="tight")
    elif show:
        plt.show()

    return ax


def _add_direction_arrows(ax, points, fractions, *, size=20, linewidth=1.8, zorder=5):
    distances = np.r_[0, np.cumsum(np.linalg.norm(np.diff(points, axis=0), axis=1))]
    length = distances[-1]
    if length < .02:
        return
    half_span = min(.005, length / 10)
    chevron = MarkerPath([(-1, .65), (0, 0), (-1, -.65)])
    for fraction in fractions:
        center = length * fraction
        x, y = (np.interp([center - half_span, center, center + half_span], distances, coord)
                for coord in points.T)
        angle = np.arctan2(y[2] - y[0], x[2] - x[0])
        marker = MarkerStyle(chevron, fillstyle="none", transform=Affine2D().rotate(angle))
        ax.plot(x[1], y[1], marker=marker, ms=size, markeredgewidth=linewidth,
                color="black", linestyle="none", zorder=zorder)


def plot_phase_portrait_with_fit(A, y0_fit, years, names, lemma, *, future_years=150):
    """Draw a three-sense replicator portrait with the fitted path and its projection."""
    A = np.asarray(A, dtype=float)
    y0_fit = np.asarray(y0_fit, dtype=float)
    years = np.asarray(years, dtype=float)
    if A.shape != (3, 3) or y0_fit.shape != (3,) or len(names) != 3:
        raise ValueError("Expected a three-sense fit")
    if (years.ndim != 1 or len(years) < 2 or not np.isfinite(years).all()
            or np.any(np.diff(years) <= 0)):
        raise ValueError("Expected at least two strictly increasing observation years")
    if not np.isfinite(future_years) or future_years < 0:
        raise ValueError("Projection length must be finite and nonnegative")

    first_year, last_year = years[0], years[-1]
    end_year = last_year + future_years
    t = np.unique(np.r_[np.linspace(first_year, end_year, int((end_year - first_year) * 5) + 2),
                        first_year, last_year])
    fitted = _simplex_coordinates(simulate_model(t, y0_fit, A, model_type="replicator"))
    ax = plot_phase_portrait(A, resolution=10, trajectories=50, T=future_years + 1000,
                             names=names, lemma=lemma, show=False,
                             background_colors=("0.55", "0.64", "0.72", "0.80", "0.87"),
                             sense_markers=True)

    color = "#0054a6"
    historical = fitted[t <= last_year]
    ax.plot(*historical.T, color=color, lw=2.6, zorder=4,
            label=f"Baseline fit ({first_year:g}–{last_year:g})")
    _add_direction_arrows(ax, historical, (.4, .8))
    if future_years:
        projected = fitted[t >= last_year]
        ax.plot(*projected.T, color=color, lw=2, linestyle="--", zorder=3,
                label=f"Projection to {end_year:g}")
        _add_direction_arrows(ax, projected, (.35, .75))
    for point, marker, year in ((fitted[0], "o", first_year),
                                (fitted[np.searchsorted(t, last_year)], "s", last_year)):
        ax.scatter(*point, marker=marker, s=48, facecolor="white", edgecolor=color,
                   linewidth=1.7, zorder=5, label=f"{year:g}")
    ax.set_title(f"Phase portrait · {lemma}", fontsize=16, pad=22)
    ax.legend(loc="upper center", bbox_to_anchor=(.5, -.05), ncol=2, frameon=False)
    return ax
