"""Compare interaction counts for matched vanilla fits and perturbation fits."""

import argparse
from collections import Counter
from pathlib import Path

import numpy as np
from matplotlib import pyplot as plt
from matplotlib.ticker import PercentFormatter

from src.analysis_pipeline.interaction_summary import DEFAULT_DATA_DIR, INTERACTION_TYPES
from src.analysis_pipeline.matrix_clasification import classify_payoff_matrix
from src.parsers.json_loader import load_lemmas
from src.perturbation_analysis import sign_agreement
from src.perturbation_analysis.perturbation_results import load_perturbation_results

OUTPUT_DIR = DEFAULT_DATA_DIR.parents[2]
DEFAULT_PERTURBATION_DIR = OUTPUT_DIR / "perturb_rand_sample_10" / "data"
RMSE_LIMIT = 0.05
MIN_COVERAGE = 0.99
ZERO_THRESHOLD = 0.0001
N_INTERVAL_RESAMPLES = 20_000
REPORT_SOURCES = (("Vanilla", "Original fit"), ("Perturbation", "Perturbation median"))
TABLE_ORDER = ("cooperation", "competition", "predation",
               "commensalism", "amensalism", "neutralism")


def summarize_comparison(vanilla, experiments):
    """Classify the median of qualifying perturbation matrices for each matched lemma."""
    groups = {
        n: {"lemmas": 0, "Vanilla": Counter(), "Perturbation": Counter(), "lemma_counts": []}
        for n in (2, 3)
    }
    for lemma, experiment in experiments.items():
        reference = vanilla.get(lemma)
        if reference is None:
            continue
        meta = experiment["meta"]
        reference_meta = reference["meta"]
        n = meta["num_species"]
        if (n not in groups or reference_meta["num_species"] != n
                or set(experiment["names"]) != set(reference["names"])
                or experiment["train_years"] != reference["years"]
                or min(meta["sum"], reference_meta["sum"]) < MIN_COVERAGE
                or not reference_meta["train_rmse"] < RMSE_LIMIT):
            continue

        matrices = [run["A"] for run in experiment["perturbations"]
                    if run["success"] and run["train_rmse"] < RMSE_LIMIT]
        if not matrices:
            continue

        group = groups[n]
        group["lemmas"] += 1
        median = np.median(matrices, axis=0)
        lemma_counts = []
        for (source, _), matrix in zip(REPORT_SOURCES, (reference["A"], median)):
            counts = classify_payoff_matrix(matrix, eps=ZERO_THRESHOLD)
            group[source].update(counts)
            lemma_counts.extend(counts[kind] for kind in INTERACTION_TYPES)
        group["lemma_counts"].append(lemma_counts)
    return groups


def format_comparison(groups):
    rows = [("Selection", "Lemmas", "Pairs", *map(str.title, INTERACTION_TYPES))]
    group_starts = set()
    for n, group in groups.items():
        group_starts.add(len(rows))
        for source, label in REPORT_SOURCES:
            counts = group[source]
            pairs = sum(counts.values())
            cells = [f"{counts[kind]} ({counts[kind] / pairs:.1%})" if pairs else "0 (—)"
                     for kind in INTERACTION_TYPES]
            rows.append((f"{n} senses / {label}", str(group["lemmas"]), str(pairs), *cells))

    widths = [max(map(len, column)) for column in zip(*rows)]
    separator = "-+-".join("-" * width for width in widths)
    lines = []
    for index, row in enumerate(rows):
        if index in group_starts:
            lines.append(separator)
        lines.append(" | ".join([row[0].ljust(widths[0])]
                                + [cell.rjust(width) for cell, width in zip(row[1:], widths[1:])]))
    return "\n".join(lines)


def format_latex_table(groups):
    sense_counts = (2, 3)
    counts = [groups[n][source] for n in sense_counts for source, _ in REPORT_SOURCES]
    pairs = [sum(column.values()) for column in counts]
    lemmas = [groups[n]["lemmas"] for n in sense_counts for _ in REPORT_SOURCES]
    labels = [rf"\textbf{{{label}}}" for _, label in REPORT_SOURCES]
    lines = [
        r"\begin{table*}[t]",
        r"\centering",
        r"\small",
        r"\begin{tabular}{lrrrr}",
        r"  \hline",
        r"  & \multicolumn{2}{c}{\textbf{2 senses}}"
        r" & \multicolumn{2}{c}{\textbf{3 senses}} \\",
        r"  \cline{2-3}\cline{4-5}",
        "  " + " & ".join([r"\textbf{Interaction type}", *labels, *labels]) + r" \\",
        r"  \hline",
    ]
    for kind in TABLE_ORDER:
        cells = [kind.title()]
        for column, total in zip(counts, pairs):
            cell = "--"
            if total:
                cell = rf"{100 * column[kind] / total:.1f}\%"
                if column[kind] == max(column.values()):
                    cell = rf"\textbf{{{cell}}}"
            cells.append(cell)
        lines.append("  " + " & ".join(cells) + r" \\")

    lines.extend([
        r"  \hline",
        "  Lemmas & " + " & ".join(map(str, lemmas)) + r" \\",
        "  Sense pairs & " + " & ".join(map(str, pairs)) + r" \\",
        r"  \hline",
        r"\end{tabular}",
        rf"\caption{{Distribution of interaction types among sense pairs for matched lemmas "
        rf"with two or three senses and at least {100 * MIN_COVERAGE:.0f}\% sense coverage. "
        rf"Original fits and successful perturbation runs have training RMSE $< {RMSE_LIMIT:g}$. "
        rf"Perturbation median uses one payoff matrix per lemma, with coefficients "
        rf"given by their medians across qualifying runs. "
        rf"Coefficients with $|A_{{ij}}| < {ZERO_THRESHOLD:g}$ are treated as zero.}}",
        r"\label{tab:perturbation-summary}",
        r"\end{table*}",
    ])
    return "\n".join(lines) + "\n"


def plot_comparison(n_senses, group, output_path):
    positions = np.arange(len(INTERACTION_TYPES))
    width = 0.34
    intervals = None
    if group["lemma_counts"]:
        # Every lemma contributes the same number of pairs to each fitted series.
        pairs_per_lemma = n_senses * (n_senses - 1) // 2
        shares_by_lemma = np.asarray(group["lemma_counts"]) / pairs_per_lemma
        intervals = sign_agreement.bootstrap_means(
            shares_by_lemma, N_INTERVAL_RESAMPLES, np.random.default_rng(42),
        ).reshape(2, len(REPORT_SOURCES), len(INTERACTION_TYPES))

    fig, ax = plt.subplots(figsize=(4.8, 3.2), layout="constrained")
    try:
        for index, ((source, label), offset, color) in enumerate(zip(
            REPORT_SOURCES, (-width / 2, width / 2), ("#3274a1", "#e1812c")
        )):
            counts = group[source]
            pairs = sum(counts.values())
            if pairs:
                shares = [counts[kind] / pairs for kind in INTERACTION_TYPES]
                centers = positions + offset
                ax.bar(centers, shares, width, color=color, label=label, zorder=2)
                lower, upper = intervals[:, index]
                ax.errorbar(centers, (lower + upper) / 2, yerr=(upper - lower) / 2,
                            fmt="none", ecolor="#202020", capsize=4, zorder=3)
            else:
                ax.bar([], [], color=color, label=label)

        ax.set_title(rf"{n_senses} senses ($\varepsilon = {ZERO_THRESHOLD}$)", fontsize=14)
        ax.set_xticks(positions, [kind.title() for kind in INTERACTION_TYPES],
                      rotation=35, ha="right", rotation_mode="anchor", fontsize=12)
        ax.set_ylabel("Share of sense pairs", fontsize=11)
        ax.tick_params(axis="y", labelsize=11)
        ax.yaxis.set_major_formatter(PercentFormatter(xmax=1))
        ax.set_ylim(0, 1)
        ax.grid(axis="y", alpha=0.25)
        ax.legend(loc="upper right", fontsize=10)
        if not group["lemmas"]:
            ax.text(0.5, 0.5, "No matched lemmas passed the filters",
                    transform=ax.transAxes, ha="center")
        fig.savefig(output_path)
    finally:
        plt.close(fig)


def format_agreement_table(results):
    columns = []
    for n_senses in (2, 3):
        result = results[n_senses]
        if result is None:
            columns.append(["--", "--", "--", "--", "0"])
            continue
        cells = []
        for key in ("coefficient", "matrix"):
            estimate = result[f"{key}_agreement"]
            low, high = result[f"{key}_interval"]
            cells.append(rf"{100 * estimate:.2f}\% [{100 * low:.2f}\%, {100 * high:.2f}\%]")
        if result["spearman"] is None:
            cells.extend(["--", "--"])
        else:
            rho, p_value = result["spearman"]
            cells.extend([f"{rho:.4f}", f"{p_value:.4g}"])
        cells.append(str(len(result["lemmas"])))
        columns.append(cells)

    labels = ("Coefficient sign agreement", "Whole-matrix sign agreement",
              r"Spearman $\rho$", r"Permutation $p$-value", "Lemmas")
    rows = ["  " + " & ".join(row) + r" \\" for row in zip(labels, *columns)]

    return "\n".join([
        r"\begin{table*}[t]",
        r"\centering",
        r"\small",
        r"\begin{tabular}{lrr}",
        r"  \hline",
        r"  \textbf{Measure} & \textbf{2 senses} & \textbf{3 senses} \\",
        r"  \hline",
        *rows[:2],
        r"  \hline",
        *rows[2:],
        r"  \hline",
        r"\end{tabular}",
        r"\caption{Robustness to perturbation for lemmas with two and three senses. "
        rf"Successful baselines with training RMSE $< {RMSE_LIMIT:g}$ are compared with all "
        rf"successful perturbation fits. Sign agreement uses off-diagonal coefficients, with "
        rf"$|A_{{ij}}| \leq {ZERO_THRESHOLD:g}$ treated as zero. Whole-matrix agreement requires "
        r"every off-diagonal sign to match. Agreement is averaged equally across lemmas "
        r"and reported with 95\% lemma-bootstrap intervals. Spearman correlation compares "
        r"baseline coefficients with per-lemma perturbation medians. The two-sided "
        r"permutation test shuffles whole lemmas.}",
        r"\label{tab:perturbation-agreement}",
        r"\end{table*}",
    ]) + "\n"


def export_comparison(groups, output_dir):
    output_dir.mkdir(parents=True, exist_ok=True)
    table_path = output_dir / "perturbation_summary.tex"
    table_path.write_text(format_latex_table(groups), encoding="utf-8")
    print(f"Saved {table_path}")
    for n_senses, group in groups.items():
        plot_path = output_dir / f"perturbation_summary_{n_senses}_senses.pdf"
        plot_comparison(n_senses, group, plot_path)
        print(f"Saved {plot_path}")
    figure_path = output_dir / "perturbation_summary_figure.tex"
    figure_path.write_text(
        r"""\begin{figure*}[t]
    \centering
    \includegraphics[width=0.48\linewidth]{latex/pict_conf_intervals/perturbation_summary_2_senses.pdf}
    \hfill
    \includegraphics[width=0.48\linewidth]{latex/pict_conf_intervals/perturbation_summary_3_senses.pdf}
    \caption{Distribution of interaction types among sense pairs for matched lemmas with two senses
    (left) and three senses (right). Original fit uses payoff matrices fitted to the original
    trajectories. Perturbation median uses one matrix per lemma, formed by taking the median of each
    coefficient across successful perturbation runs with training RMSE $< 0.05$. Error bars show 95\%
    percentile bootstrap confidence intervals obtained by resampling whole lemmas with replacement
    within each group, using the same resampled lemmas for both series.}
    \label{fig:perturbation-summary}
\end{figure*}
""",
        encoding="utf-8",
    )
    print(f"Saved {figure_path}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--vanilla-dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument("--perturbation-dir", type=Path, default=DEFAULT_PERTURBATION_DIR)
    parser.add_argument("--output-dir", type=Path, help="Export LaTeX tables and PDF plots")
    args = parser.parse_args()
    try:
        vanilla = load_lemmas(args.vanilla_dir)
        if not vanilla:
            raise ValueError(f"No vanilla lemma JSON files found in {args.vanilla_dir}")
        experiments = load_perturbation_results(args.perturbation_dir)
    except (ValueError, OSError) as error:
        parser.error(str(error))

    print(f"Perturbation data from {args.perturbation_dir}")
    print(f"Matched lemmas with the same senses and training years. Minimum coverage = {MIN_COVERAGE:g}.")
    print(f"Original fits and successful perturbation runs require training RMSE < {RMSE_LIMIT:g}.")
    print("Perturbation counts use one median payoff matrix per lemma from qualifying runs.")
    print(f"Coefficients with |A| < {ZERO_THRESHOLD:g} count as zero.")
    groups = summarize_comparison(vanilla, experiments)
    print(format_comparison(groups))
    agreement = {
        n: sign_agreement.analyze_experiments(
            experiments, n_senses=n, rmse_limit=RMSE_LIMIT, zero_threshold=ZERO_THRESHOLD,
            source=args.perturbation_dir,
        )
        for n in groups
    }
    if args.output_dir is not None:
        export_comparison(groups, args.output_dir)
        path = args.output_dir / "perturbation_agreement.tex"
        path.write_text(format_agreement_table(agreement), encoding="utf-8")
        print(f"Saved {path}")


if __name__ == "__main__":
    main()
