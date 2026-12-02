import numpy as np
import matplotlib.pyplot as plt

from src.replicator_pipeline.numeric_model_v2 import simulate_model

SQRT3 = np.sqrt(3)


def bc_to_xy(p):
    """
    Barycentric -> Cartesian coordinates.
    p = (x1,x2,x3), sum=1
    """

    x1, x2, x3 = p
    x = x2 + 0.5 * x3
    y = SQRT3 / 2 * x3

    return np.array([x, y])


def draw_simplex(ax, names):
    tri = np.array([[0, 0], [1, 0], [0.5, SQRT3 / 2], [0, 0]])

    ax.plot(tri[:, 0], tri[:, 1], color="black", lw=1.5)
    ax.text(-0.02, -0.02, names[0], ha="right", va="top", fontsize=11)
    ax.text(1.02, -0.02, names[1], ha="left", va="top", fontsize=11)
    ax.text(0.5, SQRT3 / 2 + 0.03, names[2], ha="center", fontsize=11)


def plot_phase_portrait(A, trajectories=None, names=None, lemma=None, loss=None, model="replicator",
        random_trajectories=40, T=300, resolution=9, ):
    fig, ax = plt.subplots(figsize=(7, 7))
    draw_simplex(ax, names)

    starts = []
    for i in range(1, resolution):
        for j in range(1, resolution - i):
            x1 = i / resolution
            x2 = j / resolution
            x3 = 1 - x1 - x2

            starts.append(np.array([x1, x2, x3]))
            t = np.linspace(0, T, 600)

            for y0 in starts:
                out = simulate_model(t, y0, A, model)

                pts = np.array([bc_to_xy(p) for p in out])

                ax.plot(pts[:, 0], pts[:, 1], color="0.82", lw=0.8, alpha=0.9, zorder=1)
                if trajectories is not None:
                    for tr in trajectories:
                        out = tr["output"]

                        pts = np.array([bc_to_xy(x) for x in out])
                        n = len(pts)
                        i1 = n // 3
                        i2 = 2 * n // 3
                        future_fraction = tr.get("future_fraction", 0.25)

                        cut = int((1 - future_fraction) * n)
                        ax.plot(pts[:i1, 0], pts[:i1, 1], lw=3, color="tab:blue", zorder=10)

                        ax.plot(pts[i1:i2, 0], pts[i1:i2, 1], lw=3, color="tab:orange", zorder=10)

                        ax.plot(pts[i2:cut, 0], pts[i2:cut, 1], lw=3, color="tab:green", zorder=10)

                        ax.plot(pts[cut:, 0], pts[cut:, 1], lw=3, color="tab:red", ls="--", zorder=10)
                        ax.scatter(pts[0, 0], pts[0, 1], s=90, facecolor="white", edgecolor="green", linewidth=2,
                                   zorder=20)

                        ax.scatter(pts[cut - 1, 0], pts[cut - 1, 1], s=90, facecolor="white", edgecolor="black",
                                   linewidth=2, zorder=20)

    if lemma is not None:
        ax.set_title(f"{lemma}\n"
                     f"{model}, loss={loss:.3g}")

    ax.set_aspect("equal")
    ax.set_xlim(-0.05, 1.05)
    ax.set_ylim(-0.05, SQRT3 / 2 + 0.05)
    ax.axis("off")
    plt.tight_layout()
    plt.show()
    return fig
