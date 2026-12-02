"""Print payoff interaction counts and proportions by sense count and training RMSE."""

import argparse
from collections import Counter
import math
from pathlib import Path

from src.analysis_pipeline.matrix_clasification import classify_payoff_matrix
from src.parsers.json_loader import load_lemmas

DEFAULT_DATA_DIR = (
    Path(__file__).resolve().parents[2] / "output" / "oed_revised2"
    / "replicator_multi-restart-10_L2-0.01_zd-True_re-False_LSODA_threshold-0.001" / "data"
)
RMSE_LIMITS = (None, 0.05, 0.03, 0.01)
INTERACTION_TYPES = (
    "cooperation", "competition", "predation", "neutralism", "commensalism", "amensalism",
)


def summarize_interactions(data, min_sum=0.99, zero_threshold=0.0001):
    """Count each unordered sense pair once and reuse its class across RMSE cuts."""
    grouped = {2: [], 3: []}
    for info in data.values():
        meta = info["meta"]
        n_senses = meta["num_species"]
        if n_senses in grouped and meta["sum"] >= min_sum:
            counts = classify_payoff_matrix(info["A"], eps=zero_threshold)
            grouped[n_senses].append((meta["train_rmse"], counts))

    rows = []
    for n_senses, fits in grouped.items():
        for limit in RMSE_LIMITS:
            counts = Counter()
            lemma_count = 0
            for rmse, fit_counts in fits:
                if limit is None or rmse < limit:
                    lemma_count += 1
                    counts.update(fit_counts)
            rows.append((limit, n_senses, lemma_count, counts))
    return rows


def format_summary(rows):
    """Show lemma retention and the share of pairs for each interaction type."""
    lemma_totals = {n_senses: count for limit, n_senses, count, _ in rows if limit is None}
    table = [("Selection", "Lemmas", "Pairs", *map(str.title, INTERACTION_TYPES))]
    group_starts = set()
    previous_senses = None
    for limit, n_senses, lemma_count, counts in rows:
        if n_senses != previous_senses:
            group_starts.add(len(table))
            previous_senses = n_senses
        pairs = sum(counts.values())
        cells = [
            f"{counts[kind]} ({counts[kind] / pairs:.1%})" if pairs else "0 (—)"
            for kind in INTERACTION_TYPES
        ]
        selection = "All selected" if limit is None else f"RMSE < {limit:g}"
        total = lemma_totals[n_senses]
        lemmas = f"{lemma_count} ({lemma_count / total:.1%})" if total else "0 (—)"
        table.append((f"{n_senses} / {selection}", lemmas, str(pairs), *cells))

    widths = [max(map(len, column)) for column in zip(*table)]
    separator = "-+-".join("-" * width for width in widths)
    lines = []
    for index, row in enumerate(table):
        if index in group_starts:
            lines.append(separator)
        lines.append(" | ".join([row[0].ljust(widths[0])]
                                + [cell.rjust(width) for cell, width in zip(row[1:], widths[1:])]))
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument("--min-sum", type=float, default=0.99, help="Minimum total sense coverage")
    parser.add_argument(
        "--zero-threshold", type=float, default=0.0001,
        help="Absolute payoff coefficients below this threshold count as zero",
    )
    args = parser.parse_args()
    if not math.isfinite(args.min_sum) or not 0 <= args.min_sum <= 1:
        parser.error("Minimum sense coverage must be between 0 and 1")
    if not math.isfinite(args.zero_threshold) or args.zero_threshold <= 0:
        parser.error("Zero threshold must be finite and positive")
    data = load_lemmas(args.input_dir)
    if not data:
        parser.error(f"No lemma JSON files found in {args.input_dir}")

    print(f"Minimum sense coverage = {args.min_sum:g}. "
          f"Coefficients with |A| < {args.zero_threshold:g} count as zero.")
    print("Lemma percentages use the full selection for the same sense count.")
    print("Interaction percentages use classified pairs within each row.")
    print(format_summary(summarize_interactions(data, args.min_sum, args.zero_threshold)))


if __name__ == "__main__":
    main()
