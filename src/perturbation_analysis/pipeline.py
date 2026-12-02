"""Run from the project root: python -m src.perturbation_analysis.pipeline."""
import argparse
from dataclasses import asdict, dataclass
import hashlib
import json
from pathlib import Path
from urllib.parse import quote
import numpy as np
from src.replicator_pipeline.replicator_experiment import (
    load_data, read_oed_word_list_file, select_top_k_meanings,
)
from .noise import perturb_trajectory, validate_trajectory
from .fitting import fit_trajectory
from .uncertainty import summarize_runs


@dataclass(frozen=True)
class Config:
    n_perturbations: int = 20
    n_restarts: int = 10
    error_rate: float = 0.062
    confidence: float = 0.95
    zero_threshold: float = 0.0001
    seed: int = 42
    lambda_l2: float = 0.01
    optimize_y0: bool = True
    zero_diagonal: bool = True
    relative_error: bool = False
    max_nfev: int = 200
    dev_data_size: int = 0

    def __post_init__(self):
        for name in ("n_perturbations", "n_restarts", "max_nfev"):
            if not isinstance(getattr(self, name), int) or getattr(self, name) < 1:
                raise ValueError(f"{name} must be a positive integer")
        if not isinstance(self.dev_data_size, int) or self.dev_data_size < 0:
            raise ValueError("dev_data_size must be a nonnegative integer")
        if not np.isfinite(self.error_rate) or not 0 <= self.error_rate <= 0.5:
            raise ValueError("error_rate must be in [0, 0.5]")
        if not 0 < self.confidence < 1:
            raise ValueError("confidence must be in (0, 1)")
        if any(not np.isfinite(x) or x < 0 for x in (self.zero_threshold, self.lambda_l2)):
            raise ValueError("Threshold and regularization must be finite and nonnegative")
        if self.seed < 0:
            raise ValueError("seed must be nonnegative")


def analyze_lemma(lemma, years, senses, total_sum, config=Config()):
    names = list(senses)
    years, observed = validate_trajectory(years, [senses[name]["y"] for name in names])
    stop = len(years) - config.dev_data_size
    if stop < 2:
        raise ValueError("At least two training timepoints are required")
    train_years, train = years[:stop], observed[:, :stop]
    # Stable per-lemma seeds make results independent of vocabulary ordering.
    digest = hashlib.sha256(lemma.encode("utf-8")).digest()
    root = np.random.SeedSequence([config.seed, int.from_bytes(digest[:8], "little")])
    streams = root.spawn(1 + 2 * config.n_perturbations)
    fit_options = {key: getattr(config, key) for key in (
        "n_restarts", "lambda_l2", "optimize_y0", "zero_diagonal", "relative_error", "max_nfev")}
    baseline = fit_trajectory(train_years, train, np.random.default_rng(streams[0]), **fit_options)
    runs = []
    for index in range(config.n_perturbations):
        noise_seed, fit_seed = streams[1 + 2*index:3 + 2*index]
        perturbed = perturb_trajectory(train, np.random.default_rng(noise_seed), config.error_rate)
        fitted = fit_trajectory(train_years, perturbed, np.random.default_rng(fit_seed), **fit_options)
        runs.append({"perturbation": index + 1, "noise_spawn_key": list(noise_seed.spawn_key),
                     "fit_spawn_key": list(fit_seed.spawn_key), "observed_train": perturbed.tolist(), **fitted})
        print(f"{lemma}: perturbation {index + 1}/{config.n_perturbations}, success={fitted['success']}", flush=True)
    return {"meta": {"schema_version": 1, "lemma": lemma, "model_type": "replicator",
                     "optimizer": "lsq", "num_species": len(names), "sum": float(total_sum),
                     "train_rmse": baseline.get("train_rmse"),
                     **asdict(config), "effective_lambda_l2": 0.05 if len(names) > 3 else config.lambda_l2,
                     "noise_model": "independent source/time transfers U(0, 2*error_rate), Dirichlet(1) destinations",
                     "noise_interpretation": "sensitivity scenario, not calibrated from identification accuracy",
                     "fit_initialization": "uniform A; perturbed initial proportions converted to softmax logits",
                     "uncertainty_conditioning": "sign intervals conditional on converged fits; fixed diagonal excluded"},
            "names": names, "proportions": {name: float(observed[i].mean()) for i, name in enumerate(names)},
            "senses": {name: {"definition": senses[name].get("definition", "")} for name in names},
            "years": years.tolist(), "observed": observed.tolist(), "train_years": train_years.tolist(),
            "A": baseline.get("A"), "y0_fit": baseline.get("y0_fit"), "baseline": baseline,
            "perturbations": runs,
            "uncertainty": summarize_runs(runs, baseline, config.confidence,
                                          config.zero_threshold, config.zero_diagonal)}


def run_whole_oed(top_k=3, begin=0, limit=None, lemmas=None,
                  output="output/perturbation_analysis", threshold=0.0001,
                  min_timepoints=10, config=Config(), *, begin_lemma=None):
    """Run the experiment from an index or an inclusive lemma in the vocabulary."""
    if begin_lemma is not None and (begin != 0 or lemmas):
        raise ValueError("begin_lemma cannot be combined with begin or lemmas")
    vocabulary = list(lemmas) if lemmas else read_oed_word_list_file("data/poly_vocab.txt")
    if begin_lemma is not None:
        try:
            begin = vocabulary.index(begin_lemma)
        except ValueError:
            raise ValueError(f"Lemma {begin_lemma!r} not found in data/poly_vocab.txt") from None
    if not lemmas:
        vocabulary = vocabulary[begin:]
    data = load_data()
    directory = Path(output) / "data"
    directory.mkdir(parents=True, exist_ok=True)
    count = 0
    paths = []
    for lemma in vocabulary:
        if limit is not None and count >= limit:
            break
        meanings = data.get(lemma, {})
        if len(meanings) != top_k:
            continue
        selected, total_sum = select_top_k_meanings(
            meanings, top_k, min_timepoints, "threshold", threshold)
        if len(selected) != top_k:
            continue
        years = next(iter(selected.values()))["x"]
        if any(not np.array_equal(sense["x"], years) for sense in selected.values()):
            raise ValueError(f"{lemma}: sense time grids differ")
        result = analyze_lemma(lemma, years, selected, total_sum, config)
        result["meta"].update({"selection_threshold": threshold, "min_timepoints": min_timepoints})
        # Encode path separators and special characters, keeping ordinary lemmas readable.
        filename = quote(lemma, safe="") + ".json"
        path = directory / filename
        temporary = path.with_suffix(".json.tmp")
        temporary.write_text(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
        temporary.replace(path)
        paths.append(path)
        count += 1
    return paths


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--top-k", type=int, default=3)
    start = parser.add_mutually_exclusive_group()
    start.add_argument("--begin", type=int, default=0)
    start.add_argument("--begin-lemma", help="Start at this lemma and continue through the vocabulary")
    parser.add_argument("--limit", type=int)
    parser.add_argument("--lemma", action="append", dest="lemmas")
    parser.add_argument("--output", default="output/perturbation_analysis")
    parser.add_argument("--threshold", type=float, default=0.001)
    parser.add_argument("--min-timepoints", type=int, default=10)
    for name, kind, default in (("n-perturbations", int, 20), ("n-restarts", int, 10),
                                ("error-rate", float, 0.062), ("confidence", float, 0.95),
                                ("zero-threshold", float, 0.0001), ("seed", int, 42),
                                ("lambda-l2", float, 0.01), ("max-nfev", int, 200),
                                ("dev-data-size", int, 0)):
        parser.add_argument("--" + name, type=kind, default=default)
    arguments = vars(parser.parse_args())
    config = Config(**{key: arguments.pop(key) for key in Config.__dataclass_fields__ if key in arguments})
    try:
        run_whole_oed(config=config, **arguments)
    except ValueError as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
