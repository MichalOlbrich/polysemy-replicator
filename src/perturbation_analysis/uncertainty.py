"""Empirical coefficient ranges and Wilson intervals for sign frequencies."""
from statistics import NormalDist
import numpy as np


def wilson_interval(successes, trials, confidence=0.95):
    if not 0 < confidence < 1 or not 0 <= successes <= trials:
        raise ValueError("Invalid confidence level or counts")
    if trials == 0:
        return None
    z = NormalDist().inv_cdf((1 + confidence) / 2)
    p = successes / trials
    denominator = 1 + z * z / trials
    center = (p + z * z / (2 * trials)) / denominator
    radius = z * np.sqrt(p * (1 - p) / trials + z * z / (4 * trials ** 2)) / denominator
    return [max(0.0, float(center - radius)), min(1.0, float(center + radius))]


def summarize_runs(runs, baseline, confidence=0.95, zero_threshold=0.0001,
                   zero_diagonal=True):
    successful = [run for run in runs if run["success"]]
    summary = {"confidence": confidence, "zero_threshold": zero_threshold,
               "n_successful": len(successful), "n_failed": len(runs) - len(successful),
               "success_rate_wilson": wilson_interval(len(successful), len(runs), confidence),
               "coefficient_intervals": "empirical perturbation quantiles; not calibrated confidence intervals",
               "coefficients": []}
    if not successful:
        return summary
    matrices = np.asarray([run["A"] for run in successful])
    reference = np.asarray(baseline["A"]) if baseline["success"] else None
    alpha = (1 - confidence) / 2
    for i in range(matrices.shape[1]):
        for j in range(matrices.shape[2]):
            values = matrices[:, i, j]
            fixed = zero_diagonal and i == j
            signs = np.where(values > zero_threshold, 1, np.where(values < -zero_threshold, -1, 0))
            item = {"row": i, "column": j, "fixed": fixed,
                    "mean": float(values.mean()), "median": float(np.median(values)),
                    "std": float(values.std(ddof=1)) if len(values) > 1 else None,
                    "empirical_interval": np.quantile(values, [alpha, 1-alpha]).tolist()}
            if not fixed:
                item["sign_frequencies"] = {}
                for name, sign in (("negative", -1), ("zero", 0), ("positive", 1)):
                    count = int(np.sum(signs == sign))
                    item["sign_frequencies"][name] = {
                        "count": count, "proportion": count / len(values),
                        "wilson_interval": wilson_interval(count, len(values), confidence)}
                if reference is not None:
                    ref = reference[i, j]
                    sign = 1 if ref > zero_threshold else -1 if ref < -zero_threshold else 0
                    count = int(np.sum(signs == sign))
                    item["baseline_sign_agreement"] = {
                        "count": count, "proportion": count / len(values),
                        "wilson_interval": wilson_interval(count, len(values), confidence)}
            summary["coefficients"].append(item)
    return summary
