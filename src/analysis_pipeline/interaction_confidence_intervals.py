"""Report and plot 95% lemma-bootstrap intervals for interaction frequencies."""

import argparse
import math
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
import numpy as np

from src.analysis_pipeline.interaction_summary import DEFAULT_DATA_DIR, INTERACTION_TYPES
from src.analysis_pipeline.matrix_clasification import classify_payoff_matrix
from src.parsers.json_loader import load_lemmas

RMSE_LIMITS = (0.05, 0.03)
SENSE_COUNTS = (2, 3)
MIN_SUM = 0.99
ZERO_THRESHOLD = 0.0001
DEFAULT_OUTPUT_DIR = DEFAULT_DATA_DIR.parents[2] / "interaction_confidence_intervals"


def bootstrap_intervals(counts, n_resamples, rng):
    """Estimate pair shares by resampling rows of per-lemma class counts."""
    n_lemmas = len(counts)
    n_pairs = counts.sum()
    replicates = np.empty((n_resamples, counts.shape[1]))
    for start in range(0, n_resamples, 128):
        end = min(start + 128, n_resamples)
        sampled = rng.integers(n_lemmas, size=(end - start, n_lemmas))
        replicates[start:end] = counts[sampled].sum(axis=1) / n_pairs
    # Each lemma in the group contributes the same number of pairs.
    lower, upper = np.quantile(replicates, [0.025, 0.975], axis=0)
    return counts.sum(axis=0) / n_pairs, lower, upper


def summarize(data, n_resamples, seed, zero_threshold=ZERO_THRESHOLD):
    """Group the fitted lemmas by sense count and apply strict RMSE cuts."""
    groups = {n_senses: [] for n_senses in SENSE_COUNTS}
    for lemma in sorted(data):
        info = data[lemma]
        meta = info["meta"]
        n_senses = meta["num_species"]
        if n_senses in groups and meta["sum"] >= MIN_SUM and meta["train_rmse"] < max(RMSE_LIMITS):
            counts = classify_payoff_matrix(info["A"], eps=zero_threshold)
            class_counts = [counts[kind] for kind in INTERACTION_TYPES]
            groups[n_senses].append((meta["train_rmse"], class_counts))

    rng = np.random.default_rng(seed)
    for n_senses, group in groups.items():
        for limit in RMSE_LIMITS:
            selected_counts = []
            for rmse, class_counts in group:
                if rmse < limit:
                    selected_counts.append(class_counts)

            counts = np.array(selected_counts, dtype=int)
            estimates = None
            if counts.size:
                estimates = bootstrap_intervals(counts, n_resamples, rng)
            yield n_senses, limit, len(counts), int(counts.sum()), estimates


def plot_intervals(n_senses, results, output_path, zero_threshold):
    positions = np.arange(len(INTERACTION_TYPES))
    width = 0.34
    fig, ax = plt.subplots(figsize=(4.8, 3.2), layout="constrained")
    try:
        for (_, limit, n_lemmas, _, estimates), offset, color in zip(
            results, (-width / 2, width / 2), ("#3274a1", "#e1812c")
        ):
            label = f"RMSE < {limit:g} ({n_lemmas} lemmas)"
            if estimates is None:
                ax.bar([], [], color=color, label=label)
                continue
            share, lower, upper = estimates
            centers = positions + offset
            ax.bar(centers, share, width, color=color, label=label, zorder=2)
            midpoint = (lower + upper) / 2
            ax.errorbar(centers, midpoint, yerr=(upper - lower) / 2,
                        fmt="none", ecolor="#202020", capsize=4, zorder=3)

        ax.set_title(rf"{n_senses} senses ($\varepsilon = {zero_threshold}$)", fontsize=14)
        labels = [kind.title() for kind in INTERACTION_TYPES]
        ax.set_xticks(positions, labels, rotation=35, ha="right", rotation_mode="anchor", fontsize=12)
        ax.set_ylabel("Share of sense pairs", fontsize=11)
        ax.tick_params(axis="y", labelsize=11)
        ax.yaxis.set_major_formatter(PercentFormatter(xmax=1))
        ax.set_ylim(0, 1)
        ax.grid(axis="y", alpha=0.25)
        ax.legend(loc="upper right", fontsize=10)
        if all(row[-1] is None for row in results):
            ax.text(0.5, 0.5, "No lemmas passed either filter",
                    transform=ax.transAxes, ha="center")
        fig.savefig(output_path)
    finally:
        plt.close(fig)


def print_interval_tables(results, zero_threshold):
    results_by_group = {}
    for n_senses, limit, n_lemmas, n_pairs, estimates in results:
        results_by_group[n_senses, limit] = estimates
        print(f"{n_senses} senses | train RMSE < {limit:g} | {n_lemmas} lemmas | {n_pairs} pairs")

    for limit in RMSE_LIMITS:
        print()
        print(r"\begin{table*}[t]")
        print(r"\centering")
        print(r"\small")
        print(r"\begin{tabular}{lrr}")
        print(r"  \hline")
        print(r"  \textbf{Interaction type} & \textbf{2 senses} & \textbf{3 senses} \\")
        print(r"  \hline")
        for kind in ("cooperation", "competition", "predation",
                     "commensalism", "amensalism", "neutralism"):
            index = INTERACTION_TYPES.index(kind)
            cells = [kind.title()]
            for n_senses in SENSE_COUNTS:
                estimates = results_by_group[n_senses, limit]
                if estimates is None:
                    cells.append("--")
                    continue
                shares, lower, upper = estimates
                share = f"{100 * shares[index]:.1f}\\%"
                if shares[index] == shares.max():
                    share = rf"\textbf{{{share}}}"
                interval = f"[{100 * lower[index]:.1f}\\%, {100 * upper[index]:.1f}\\%]"
                cells.append(f"{share} {interval}")
            print("  " + " & ".join(cells) + r" \\")
        print(r"  \hline")
        print(r"\end{tabular}")
        print(rf"\caption{{Interaction frequencies for lemmas with training RMSE $< {limit:g}$. "
              rf"Cells show the share of sense pairs and its 95\% lemma-bootstrap interval. "
              rf"Coefficients with $|A| < {zero_threshold}$ are treated as zero.}}")
        print(rf"\label{{tab:interaction-ci-rmse-{limit:g}-zero-{zero_threshold}}}")
        print(r"\end{table*}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--n-resamples", type=int, default=20_000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--zero-threshold", type=float, default=ZERO_THRESHOLD,
        help="Absolute payoff coefficients below this threshold count as zero (default: %(default)g)",
    )
    args = parser.parse_args()
    if args.n_resamples < 1:
        parser.error("--n-resamples must be positive")
    if args.seed < 0:
        parser.error("--seed must be nonnegative")
    if not math.isfinite(args.zero_threshold) or args.zero_threshold <= 0:
        parser.error("--zero-threshold must be finite and positive")

    run_analysis(args.input_dir, args.output_dir, args.n_resamples, args.seed, args.zero_threshold)


def run_analysis(input_dir=DEFAULT_DATA_DIR, output_dir=DEFAULT_OUTPUT_DIR,
                 n_resamples=20_000, seed=42, zero_threshold=ZERO_THRESHOLD):
    data = load_lemmas(input_dir)
    if not data:
        raise ValueError(f"No lemma JSON files found in {input_dir}")

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    results = list(summarize(data, n_resamples, seed, zero_threshold=zero_threshold))
    print(f"95% percentile intervals from {n_resamples:,} lemma bootstrap resamples.")
    print(f"Minimum sense coverage = {MIN_SUM:g}. "
          f"Absolute coefficients < {zero_threshold:g} count as zero.")
    print_interval_tables(results, zero_threshold)
    for n_senses in SENSE_COUNTS:
        group = [row for row in results if row[0] == n_senses]
        filename = f"interaction_confidence_intervals_{n_senses}_senses_zero-threshold-{zero_threshold}.pdf"
        output_path = output_dir / filename
        plot_intervals(n_senses, group, output_path, zero_threshold)
        print(f"Saved {output_path}")


if __name__ == "__main__":
    main()
