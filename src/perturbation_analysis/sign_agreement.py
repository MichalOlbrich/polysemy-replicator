"""Compare fitted payoff signs between original and perturbed trajectories."""

import numpy as np
from scipy.stats import rankdata

from src.perturbation_analysis.perturbation_results import load_perturbation_results


def get_off_diagonal(fit, mask, lemma):
    matrix = np.asarray(fit["A"], dtype=float)
    if matrix.shape != mask.shape or not np.isfinite(matrix).all():
        raise ValueError(f"{lemma}: invalid payoff matrix")
    return matrix[mask]


def get_signs(values, zero_threshold):
    signs = np.zeros(values.shape, dtype=int)
    signs[values < -zero_threshold] = -1
    signs[values > zero_threshold] = 1
    return signs


def summarize_lemma(lemma, experiment, mask, zero_threshold):
    baseline = get_off_diagonal(experiment["baseline"], mask, lemma)
    perturbations = []
    for fit in experiment["perturbations"]:
        if fit["success"]:
            perturbations.append(get_off_diagonal(fit, mask, lemma))

    if not perturbations:
        return None

    perturbations = np.array(perturbations)
    baseline_signs = get_signs(baseline, zero_threshold)
    perturbation_signs = get_signs(perturbations, zero_threshold)
    matches = perturbation_signs == baseline_signs

    transitions = np.zeros((3, 3), dtype=int)
    np.add.at(transitions, (baseline_signs + 1, perturbation_signs + 1), 1)
    return {
        "n_successful": len(perturbations),
        "coefficient_agreement": float(matches.mean()),
        "matrix_agreement": float(matches.all(axis=1).mean()),
        "transitions": transitions / matches.size,
        "baseline": baseline,
        "median_perturbation": np.median(perturbations, axis=0),
    }


def bootstrap_means(values, n_resamples, rng):
    """Resample complete lemmas, keeping both agreement measures paired."""
    n_lemmas = len(values)
    means = np.empty((n_resamples, values.shape[1]))
    for start in range(0, n_resamples, 128):
        end = min(start + 128, n_resamples)
        indices = rng.integers(n_lemmas, size=(end - start, n_lemmas))
        means[start:end] = values[indices].mean(axis=1)

    return np.quantile(means, [0.025, 0.975], axis=0)


def spearman_test(baselines, medians, n_permutations, rng):
    """Test association by permuting rows of median coefficients across lemmas."""
    if len(baselines) < 2:
        return None

    baseline_ranks = rankdata(baselines).reshape(baselines.shape)
    median_ranks = rankdata(medians).reshape(medians.shape)
    baseline_ranks -= baseline_ranks.mean()
    median_ranks -= median_ranks.mean()
    denominator = np.linalg.norm(baseline_ranks) * np.linalg.norm(median_ranks)
    if denominator == 0:
        return None

    observed = np.sum(baseline_ranks * median_ranks)
    extreme = 0
    for _ in range(n_permutations):
        indices = rng.permutation(len(medians))
        permuted = np.sum(baseline_ranks * median_ranks[indices])
        if abs(permuted) >= abs(observed):
            extreme += 1

    rho = float(observed / denominator)
    p_value = (extreme + 1) / (n_permutations + 1)
    return rho, p_value


def run_analysis(path, n_senses=2, rmse_limit=0.05, zero_threshold=0.0001,
                 n_resamples=10_000, n_permutations=9_999, seed=42):
    return analyze_experiments(load_perturbation_results(path), n_senses, rmse_limit,
                               zero_threshold, n_resamples, n_permutations, seed,
                               source=path)


def analyze_experiments(experiments, n_senses=2, rmse_limit=0.05, zero_threshold=0.0001,
                        n_resamples=10_000, n_permutations=9_999, seed=42, *, source=None):
    if n_senses not in (2, 3):
        raise ValueError("n_senses must be 2 or 3")
    if not np.isfinite(rmse_limit) or rmse_limit <= 0:
        raise ValueError("rmse_limit must be finite and positive")
    if not np.isfinite(zero_threshold) or zero_threshold < 0:
        raise ValueError("zero_threshold must be finite and nonnegative")
    if n_resamples < 1 or n_permutations < 1:
        raise ValueError("Resample and permutation counts must be positive")

    mask = ~np.eye(n_senses, dtype=bool)
    lemmas = {}
    n_candidates = 0
    n_eligible = 0
    n_attempted = 0
    n_successful = 0
    for lemma, experiment in experiments.items():
        meta = experiment["meta"]
        if meta["num_species"] != n_senses:
            continue

        n_candidates += 1
        baseline = experiment["baseline"]
        if not baseline["success"] or not baseline["train_rmse"] < rmse_limit:
            continue
        if not meta["zero_diagonal"]:
            raise ValueError(f"{lemma}: sign comparison requires a fixed zero diagonal")

        n_eligible += 1
        n_attempted += len(experiment["perturbations"])
        summary = summarize_lemma(lemma, experiment, mask, zero_threshold)
        if summary is not None:
            lemmas[lemma] = summary
            n_successful += summary["n_successful"]

    prefix = f"{source} | " if source is not None else ""
    print(f"{prefix}{n_senses} senses | baseline train RMSE < {rmse_limit:g}")
    print(f"Lemmas: {n_candidates} available, {n_eligible} eligible, {len(lemmas)} analyzed.")
    print(f"Successful perturbation fits among eligible lemmas: {n_successful}/{n_attempted}.")
    if not lemmas:
        print("No eligible lemmas with a successful perturbation fit.")
        return None

    agreement = []
    transitions = []
    baselines = []
    medians = []
    for summary in lemmas.values():
        agreement.append([summary["coefficient_agreement"], summary["matrix_agreement"]])
        transitions.append(summary["transitions"])
        baselines.append(summary["baseline"])
        medians.append(summary["median_perturbation"])

    agreement = np.array(agreement)
    estimates = agreement.mean(axis=0)
    rng = np.random.default_rng(seed)
    intervals = bootstrap_means(agreement, n_resamples, rng)
    transitions = np.mean(transitions, axis=0)
    correlation = spearman_test(np.array(baselines), np.array(medians), n_permutations, rng)

    print(f"Zero sign: |A| <= {zero_threshold:g}. Off-diagonal coefficients only.")
    print("Agreement with equal weight per lemma and 95% lemma-bootstrap intervals:")
    print(f"  Coefficients: {estimates[0]:.2%} [{intervals[0, 0]:.2%}, {intervals[1, 0]:.2%}]")
    print(f"  Whole matrix: {estimates[1]:.2%} [{intervals[0, 1]:.2%}, {intervals[1, 1]:.2%}]")
    print("Sign transitions (% of all coefficients, equal weight per lemma)")
    print(f"{'Baseline':>8} | {'Pert. -':>8} {'Pert. 0':>8} {'Pert. +':>8}")
    for sign, row in zip(("-", "0", "+"), transitions):
        print(f"{sign:>8} | {row[0]:8.2%} {row[1]:8.2%} {row[2]:8.2%}")

    if correlation is None:
        print("Spearman rho unavailable (fewer than two lemmas or constant coefficients).")
    else:
        rho, p_value = correlation
        print(f"Spearman rho (baseline vs. perturbation median): {rho:.4f}, p = {p_value:.4g}")
        print(f"Two-sided permutation test with {n_permutations:,} shuffles of whole lemmas.")

    return {
        "lemmas": lemmas,
        "coefficient_agreement": float(estimates[0]),
        "matrix_agreement": float(estimates[1]),
        "coefficient_interval": intervals[:, 0],
        "matrix_interval": intervals[:, 1],
        "transitions": transitions,
        "spearman": correlation,
    }
