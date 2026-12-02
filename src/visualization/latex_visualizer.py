from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.gridspec import GridSpec


def plot_A_matrix(A, names, ax, cmap):
    import numpy as np
    N = len(names)
    vlim = np.max(np.abs(A)) + 1e-8
    # vlim = 2

    im = ax.imshow(A, cmap=cmap, vmin=-vlim, vmax=vlim, aspect="equal")

    # ax.set_xticks(range(N))
    ax.set_yticks(range(N))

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


def save_matrix(A, names, filename):
    cmap = LinearSegmentedColormap.from_list("red_white_green", ["red", "white", "green"])

    fig, ax = plt.subplots(figsize=(4.5, 4.5))

    im = plot_A_matrix(A, names, ax, cmap)

    fig.colorbar(im, ax=ax, shrink=0.6)

    plt.tight_layout()

    fig.savefig(filename, dpi=300, bbox_inches="tight")
    plt.close(fig)


def save_timeseries(loss, senses, years, populations, output, t_dense, names, total_sum, source, optimizer, model_type,
        best_restart, total_restarts, filename, ):
    years = np.asarray(years)
    present_year_t = (years[-1] - years[0]) * 5
    populations = np.asarray(populations)

    output = np.asarray(output)

    markers = ["o", "s", "^", "D", "v", "P", "X", "*", "<", ">"]

    fig, ax = plt.subplots(figsize=(5, 4))

    for i in range(len(names)):
        color = f"C{i}"
        marker = markers[i % len(markers)]

        definition = senses[names[i]].get("definition", "")
        if len(definition) > 50:
            definition = f"{definition[:47]}..."
        label = f"{names[i]}: {definition}"

        ax.scatter(years, populations[i], color=color, edgecolor="black", linewidth=0.5, s=35, marker=marker,
                   zorder=3, label=label,)

        ax.plot(t_dense[:present_year_t], output[:present_year_t, i], color=color, linewidth=2)
        ax.plot(t_dense[present_year_t:], output[present_year_t:, i], color=color, linewidth=2, linestyle="--")

    ax.set_xlabel("Year")
    ax.set_ylabel("Frequency")
    ax.grid(alpha=0.3)
    ax.set_ylim(0, 1)
    ax.set_xlim(1825, max(t_dense)+5)
    ax.legend(fontsize=9, loc="upper center", bbox_to_anchor=(0.5, -0.22), ncol=1, )

    plt.tight_layout()

    # fig.savefig(filename, dpi=300, bbox_inches="tight")
    fig.savefig(filename, dpi=300,)
    plt.close(fig)


def pretty_plot_compound(A, loss, senses, years, num_species, populations, total_sum, t, output, names, source="",
        optimizer="", model_type="", path="", best_restart=0, total_restarts=0, save=True):
    """
    Single shared plot for all species.
    Keeps original styling (markers, colors, lines),
    only removes subplots.
    """


    save_path = f"output/latex/{model_type}"
    Path(save_path).mkdir(parents=True, exist_ok=True)

    fig = plt.figure(figsize=(12, 2.5 * num_species))
    gs = GridSpec(1, 2, width_ratios=[2.5, 1.5], wspace=0.3)

    ax_A = fig.add_subplot(gs[0, 1])
    cmap = LinearSegmentedColormap.from_list("red_white_green", ["red", "white", "green"])

    im = plot_A_matrix(A, names, ax_A, cmap)

    fig.colorbar(im, ax=ax_A, fraction=0.046, pad=0.04)
    fig.subplots_adjust(bottom=0.25)
    fig.suptitle(
        f"{model_type} | {source} | {optimizer} | loss: {loss:.4f} | best-restart: {best_restart}/{total_restarts} | total_sum:{total_sum:.4f}")

    plt.tight_layout()


    path = f"{save_path}/pictures/n-{num_species}"
    Path(path).mkdir(parents=True, exist_ok=True)
    path = f"{path}/n-{num_species}_{source}"
    save_timeseries(loss, senses, years, populations, output, t, names, total_sum, source, optimizer, model_type,
                    best_restart, total_restarts, str(path) + "_timeseries.pdf", )

    save_matrix(A, names, str(path) + "_matrix.png", )
