"""Count payoff coefficient signs and pairwise patterns across enriched OED fits."""

import argparse
from collections import Counter
import json
import math
from pathlib import Path

from src.analysis_pipeline.matrix_clasification import classify_payoff_matrix
from src.jacobian_analysis.jacobian_pipeline import DEFAULT_OUTPUT

COEFFICIENT_SIGN_LABELS = {
    1: "positive",
    -1: "negative",
    0: "practical_zero",
    None: "undetermined",
}


def classify_interval(parameter, zero_threshold=0.0):
    interval = parameter and parameter["confidence_interval"]
    if interval is None:
        return None
    lower, upper = interval
    if lower > zero_threshold:
        return 1
    if upper < -zero_threshold:
        return -1
    if zero_threshold > 0 and lower >= -zero_threshold and upper <= zero_threshold:
        return 0
    return None


def summarize_interactions(input_dir, max_rmse=None, min_sum=None, zero_threshold=0.0):
    """Group fits by configuration, species count and interval confidence level."""
    if not math.isfinite(zero_threshold) or zero_threshold < 0:
        raise ValueError("Zero threshold must be finite and non-negative")
    if max_rmse is not None and (not math.isfinite(max_rmse) or max_rmse < 0):
        raise ValueError("Maximum RMSE must be finite and non-negative")
    paths = sorted(Path(input_dir).rglob("*.json"))
    if not paths:
        raise ValueError(f"No JSON files in {input_dir}")

    groups = {}
    for path in paths:
        with path.open(encoding="utf-8") as stream:
            data = json.load(stream)
        meta = data["meta"]
        n = meta["num_species"]
        analysis = data["jacobian_analysis"]
        key = (meta["model_type"], n, analysis.get("confidence_level"))
        if key not in groups:
            counts = classify_payoff_matrix([[0]], eps=0.5)
            counts["undetermined"] = 0
            groups[key] = {
                "model_type": key[0], "num_species": n, "confidence_level": key[2],
                "total_fits": 0, "included_fits": 0, "fit_statuses": Counter(),
                "counts": counts,
                "coefficient_counts": dict.fromkeys(COEFFICIENT_SIGN_LABELS.values(), 0),
            }

        group = groups[key]
        group["total_fits"] += 1
        # Match analysis_revised's strict upper bound and inclusive coverage cutoff.
        if max_rmse is not None and not meta["train_rmse"] < max_rmse:
            continue
        if min_sum is not None and not meta["sum"] >= min_sum:
            continue

        group["included_fits"] += 1
        group["fit_statuses"][analysis["status"]] += 1
        payoffs = analysis.get("payoff_parameters") if analysis["status"] == "ok" else None
        for i in range(n):
            for j in range(i + 1, n):
                a = classify_interval(payoffs[i][j], zero_threshold) if payoffs else None
                b = classify_interval(payoffs[j][i], zero_threshold) if payoffs else None
                for sign in (a, b):
                    group["coefficient_counts"][COEFFICIENT_SIGN_LABELS[sign]] += 1
                if a is None or b is None:
                    group["counts"]["undetermined"] += 1
                else:
                    counts = classify_payoff_matrix([[0, a], [b, 0]], eps=0.5)
                    for interaction, count in counts.items():
                        group["counts"][interaction] += count

    for group in groups.values():
        total = sum(group["counts"].values())
        group["total_pairs"] = total
        group["proportions"] = {
            interaction: count / total if total else None
            for interaction, count in group["counts"].items()
        }
    return list(groups.values())


def total_coefficient_counts(groups):
    """Sum the directional coefficient counts across all filtered groups."""
    totals = Counter(dict.fromkeys(COEFFICIENT_SIGN_LABELS.values(), 0))
    for group in groups:
        totals.update(group["coefficient_counts"])
    return dict(totals)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--max-rmse", type=float, help="Keep fits with train RMSE below this value")
    parser.add_argument("--min-sum", type=float, help="Keep fits with at least this total coverage")
    parser.add_argument(
        "--zero-threshold", type=float, default=0.0,
        help="A confidence interval contained in this symmetric band indicates practical zero",
    )
    args = parser.parse_args()
    try:
        groups = summarize_interactions(args.input_dir, args.max_rmse, args.min_sum, args.zero_threshold)
    except ValueError as error:
        parser.error(str(error))
    report = {"max_rmse": args.max_rmse, "min_sum": args.min_sum,
              "zero_threshold": args.zero_threshold,
              "coefficient_counts": total_coefficient_counts(groups), "groups": groups}
    print(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
