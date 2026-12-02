from pathlib import Path

import matplotlib.pyplot as plt

from src.visualization import phase_portrait


def pretty_plot(years, num_species, populations, t, output, names, source, optimizer, model_type):
    from matplotlib.ticker import PercentFormatter
    fig, axes = plt.subplots(num_species, 1, figsize=(7, 2.5 * num_species), squeeze=False, )
    axes = axes.flatten()

    for i in range(num_species):
        ax = axes[i]
        color = f"C{i}"

        ax.scatter(years, populations[i], color=color, edgecolor="black", linewidth=0.5, s=40, alpha=0.8,
                   label=f"{names[i]} data", zorder=3, )

        ax.plot(t, output[:, i], color=color, linewidth=2, label=f"{names[i]} model", )

        ax.set_ylabel(names[i])

        # procenta
        # ax.set_ylim(0, 1)
        ax.yaxis.set_major_formatter(PercentFormatter(1.0))

        # jemná mřížka
        ax.grid(True, alpha=0.3)

        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

        # legenda u každého grafu
        ax.legend()

        # popisek x osy u každého subplotu
        ax.set_xlabel("Year")

    plt.tight_layout()
    plt.savefig(f"output/model_fit_{source}_{model_type}_{optimizer}.png", dpi=300, bbox_inches="tight")  # plt.show()


import matplotlib.pyplot as plt
import numpy as np

from matplotlib.colors import LinearSegmentedColormap


def make_cmap():
    return LinearSegmentedColormap.from_list("red_white_green", ["red", "white", "green"])


import numpy as np
import matplotlib.pyplot as plt
import math


def plot_A_matrix(A, names, ax, cmap):
    import numpy as np
    N = len(names)
    vlim = np.max(np.abs(A)) + 1e-8

    im = ax.imshow(A, cmap=cmap, vmin=-vlim, vmax=vlim, aspect="equal")

    ax.set_xticks(range(N))
    ax.set_yticks(range(N))

    ax.set_xticklabels(names, rotation=90, fontsize=8)
    ax.set_yticklabels(names, fontsize=8)

    ax.set_title("Interaction matrix A")

    # ----------------------------
    # NUMBERS IN CELLS
    # ----------------------------
    for i in range(N):
        for j in range(N):
            val = A[i, j]

            ax.text(j, i, f"{val:.3f}", ha="center", va="center", fontsize=8, color="black"
                # můžeš změnit podle kontrastu
            )

    return im


import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec


def pretty_plot_compound(A, train_rmse, senses, years, num_species, populations, total_sum, t_dense, output, names, source="", optimizer="",
        model_type="", path="", best_restart=0, total_restarts = 0, save = False, dev_size = 0):
    """
    Single shared plot for all species.
    Keeps original styling (markers, colors, lines),
    only removes subplots.
    """
    years = np.asarray(years)
    train_size = len(years) - dev_size
    n_dev_points = (dev_size * 10) * 5
    n_dev_points_limit = int((years[-1] - years[0]) * 5)
    n_train_points_limit = n_dev_points_limit - n_dev_points


    populations = np.asarray(populations)
    output = np.asarray(output)

    markers = ["o", "s", "^", "D", "v", "P", "X", "*", "<", ">"]

    fig = plt.figure(figsize=(12, 2.5 * num_species))
    gs = GridSpec(1, 2, width_ratios=[2.5, 1.5], wspace=0.3)
    ax = fig.add_subplot(gs[0, 0])

    # data + model for each species in same axis
    for i in range(num_species):
        color = f"C{i}"
        marker = markers[i % len(markers)]
        definition = senses[names[i]].get("definition", "")
        label = f"[{float(np.mean(populations[i])):.3f}] {names[i]}: {definition}"

        ax.scatter(years[:train_size], populations[i][:train_size], color=color, edgecolor="black", linewidth=0.5, s=40, alpha=0.8, marker=marker,
                   label=label, zorder=3, )
        ax.scatter(years[train_size:-1], populations[i][train_size:-1], facecolor='none', edgecolor=color, linewidth=1, s=40, alpha=0.8, marker=marker,
                    zorder=3, )

        ax.plot(t_dense[:n_train_points_limit], output[:n_train_points_limit, i], color=color, linewidth=2)
        ax.plot(t_dense[n_train_points_limit:n_dev_points_limit], output[n_train_points_limit:n_dev_points_limit, i], color=color, linewidth=2, linestyle=":" )
        ax.plot(t_dense[n_dev_points_limit:], output[n_dev_points_limit:, i], color=color, linewidth=2, linestyle="--" )

    ax.set_xlabel("time")
    ax.set_ylabel("frequency")
    ax.set_ylim(0, 1)
    ax.set_xlim(1810, max(t_dense))
    ax.grid(True, alpha=0.3)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.20), fontsize=8, frameon=True, ncol=1, )

    ax_A = fig.add_subplot(gs[0, 1])
    cmap = LinearSegmentedColormap.from_list("red_white_green", ["red", "white", "green"])

    im = plot_A_matrix(A, names, ax_A, cmap)

    fig.colorbar(im, ax=ax_A, fraction=0.046, pad=0.04)
    fig.subplots_adjust(bottom=0.25)
    fig.suptitle(f"{model_type} | {source} | {optimizer} | tRMSE: {train_rmse:.4f} | best-restart: {best_restart}/{total_restarts} | total_sum:{total_sum:.4f}")

    plt.tight_layout()

    path = f"{path}/pictures/n-meanings-{num_species}"
    if train_rmse > 0.05:
        path = f"{path}/bad_fits"
    if save:
        Path(path).mkdir(parents=True, exist_ok=True)
        plt.savefig(f"{path}/{source}_{model_type}_{optimizer}.png", dpi=300,
                    bbox_inches="tight")
    else:
        plt.show()


def pretty_plot2(senses, years, num_species, populations, t, output, names, source="", optimizer="", model_type="", ):
    """
    Single shared plot for all species.
    Keeps original styling (markers, colors, lines),
    only removes subplots.
    """

    years = np.asarray(years)
    populations = np.asarray(populations)
    output = np.asarray(output)

    fig, ax = plt.subplots(figsize=(7, 2.5 * num_species))
    markers = ["o", "s", "^", "D", "v", "P", "X", "*", "<", ">"]
    # data + model for each species in same axis
    for i in range(num_species):
        color = f"C{i}"
        marker = markers[i % len(markers)]
        definition = senses[names[i]].get("definition", "")
        label = f"{names[i]}: {definition}"

        ax.scatter(years, populations[i], color=color, edgecolor="black", linewidth=0.5, s=40, alpha=0.8, marker=marker,
                   label=label, zorder=3, )

        ax.plot(t, output[:, i], color=color, linewidth=2)

    ax.set_xlabel("time")
    ax.set_ylabel("frequency")

    ax.grid(True, alpha=0.3)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.20), fontsize=8, frameon=True, ncol=1, )

    fig.subplots_adjust(bottom=0.25)
    fig.suptitle(f"{model_type} | {source} | {optimizer}")

    plt.tight_layout()
    plt.show()
    plt.savefig(f"output/model_fit_{source}_{model_type}_{optimizer}.png", dpi=300, bbox_inches="tight")  # plt.show()
    return fig


def basic_plot(years, num_species, populations, t, output, names):
    fig, axes = plt.subplots(num_species, 1, figsize=(7, 2.5 * num_species), squeeze=False)
    axes = axes.flatten()

    for i in range(num_species):
        axes[i].scatter(years, populations[i], label=f"{names[i]} data")
        axes[i].plot(t, output[:, i], label=f"{names[i]} model")
        axes[i].set_ylabel(names[i])
        axes[i].legend()

    axes[-1].set_xlabel("Time")

    plt.tight_layout()
    plt.show()
