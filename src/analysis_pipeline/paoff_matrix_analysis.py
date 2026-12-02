import matplotlib.pyplot as plt
import numpy as np


def plot_coefficient_distribution(data, bins_per_decade=5, title=None):
    magnitudes = []
    for info in data.values():
        A = np.asarray(info["A"], dtype=float)
        off_diagonal = ~np.eye(A.shape[0], dtype=bool)
        magnitudes.extend(np.abs(A[off_diagonal]))

    magnitudes = np.asarray(magnitudes, dtype=float)
    magnitudes = magnitudes[np.isfinite(magnitudes)]
    if magnitudes.size == 0:
        raise ValueError("No finite off-diagonal coefficients in the data.")

    zero_count = np.count_nonzero(magnitudes == 0)
    positive = magnitudes[magnitudes > 0]

    # Základní rozsah je 10⁻⁵ až 1. Podle dat se rozšíří na celé řády.
    min_exponent, max_exponent = -5, 0
    if positive.size:
        min_exponent = min(min_exponent, int(np.floor(np.log10(positive.min()))))
        max_exponent = max(max_exponent, int(np.ceil(np.log10(positive.max()))))

    n_bins = (max_exponent - min_exponent) * bins_per_decade
    bin_edges = np.logspace(min_exponent, max_exponent, n_bins + 1)

    fig, ax = plt.subplots(figsize=(8, 4))
    ax.hist(positive, bins=bin_edges, color="tab:blue", edgecolor="white")
    ax.set(
        xscale="log",
        xlim=(bin_edges[0], bin_edges[-1]),
        xlabel=r"Absolute coefficient value $|A_{ij}|$",
        ylabel="Number of coefficients",
        title=title or "Distribution of interaction coefficient magnitudes",
    )
    ax.text(
        0.02, 0.97,
        f"Exact zeros: {zero_count} of {magnitudes.size}",
        transform=ax.transAxes,
        va="top",
    )
    fig.tight_layout()
    return ax