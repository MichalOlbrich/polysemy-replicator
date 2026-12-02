import argparse
import hashlib
import json
import signal
import subprocess
import sys

from src.replicator_pipeline import statistics_tools, numeric_modeling, numeric_model_v2, numeric_model_v3


def load_data():
    import pickle as p
    with open('data/prob_fitting_10.data', 'rb') as f:
        d = p.load(f)

    return d


def select_top_k_meanings(meanings, k, min_timepoints=19, condition="top_k", threshold=0.05):
    """
    Select k most prominent meanings and normalize frequencies.

    Meanings with fewer than min_timepoints observations
    are discarded.
    """

    # filter meanings with too few observations
    if condition == "top_k":
        filtered = {name: data for name, data in meanings.items() if len(data["y"]) >= min_timepoints}
        ranked = sorted(filtered.items(), key=lambda item: sum(item[1]["y"]), reverse=True, )
        selected = ranked[:k]
    elif condition == "threshold":
        filtered = {name: data for name, data in meanings.items() if
                    len(data["y"]) >= min_timepoints and np.mean(data["y"]) >= threshold}
        ranked = sorted(filtered.items(), key=lambda item: sum(item[1]["y"]), reverse=True, )
        selected = ranked

    total_sum = sum(np.mean(data["y"]) for meaning, data in selected)

    if not selected:
        return {}, 0.0

    years = len(selected[0][1]["y"])
    totals = [0.0] * years

    for _, sense_data in selected:
        for i, value in enumerate(sense_data["y"]):
            totals[i] += value

    result = {}
    for sense_name, sense_data in selected:
        normalized_y = []
        for value, total in zip(sense_data["y"], totals):
            if total > 0:
                normalized_y.append(value / total)
            else:
                normalized_y.append(0.0)

        result[sense_name] = {**sense_data, "y": normalized_y, }

    return result, total_sum


import numpy as np


def read_oed_word_list_file(oed_word_list_file_path):
    word_list = []
    with open(oed_word_list_file_path) as f:
        for line in f:
            word_list.append(line.strip())
        return word_list


def run_whole_oed(begin=0, top_k=3, save=True, compute=True, *, lemma=None, limit=None,
                  output_dir="output/oed_robust", n_restarts=10, seed=None,
                  timeout=180, plot=True):
    data = load_data()
    oed = [lemma] if lemma is not None else read_oed_word_list_file("data/poly_vocab.txt")[begin:]
    completed = failed = 0
    for lemma in oed:
        if limit is not None and completed + failed >= limit:
            break
        try:
            completed += run_replicator_experiment(
                data, lemma, top_k, save, compute, isolate=save,
                output_dir=output_dir, n_restarts=n_restarts, seed=seed, timeout=timeout, plot=plot,
            )
        except numeric_model_v3.FitFailed as error:
            failed += 1
            print(f"{lemma} | Skipped: {error}", flush=True)

    print(f"Completed: {completed} | Failed: {failed}", flush=True)
    return failed


def run_replicator_experiment(data, lemma, top_k=3, save=True, compute=True, *,
                              isolate=False, output_dir="output/oed_robust",
                              n_restarts=10, seed=None, timeout=180, plot=True):
    if len(data.get(lemma, {})) != top_k:
        return 0
    first_sense = next(iter(data[lemma]))
    years = data[lemma][first_sense]["x"]

    # top_k = min(len(data[lemma]), top_k)
    criterium = "threshold"
    # threshold = 0.10
    threshold = 0.001
    top_meanings, total_sum = select_top_k_meanings(data[lemma], k=top_k, min_timepoints = 10,  condition=criterium, threshold=threshold)

    print(f"{lemma} | Senses: {len(data[lemma])}", flush=True)
    if len(top_meanings) != top_k:
        print(f"{lemma} | Skipped: {len(top_meanings)} qualifying senses, expected {top_k}", flush=True)
        return 0

    if compute:
        lemma_seed = None if seed is None else int.from_bytes(
            hashlib.sha256(f"{seed}:{lemma}".encode()).digest()[:8], "big",
        )
        arguments = dict(
            years=np.asarray(years).tolist(),
            senses={name: {"y": info["y"], "definition": info.get("definition", "")}
                    for name, info in top_meanings.items()},
            total_sum=float(total_sum), source=lemma, save=save, criterium=criterium,
            threshold=threshold, n_restarts=n_restarts, seed=lemma_seed,
            output_dir=str(output_dir), plot=plot,
        )
        if isolate:
            run_fit_worker(arguments, timeout)
        else:
            numeric_model_v3.fit_competition_model_multiple_restarts(**arguments)
    return 1


def run_fit_worker(arguments, timeout):
    """Isolate native crashes and enforce a wall-clock limit for each attempt."""
    command = [sys.executable, "-u", "-m", __spec__.name, "--fit-worker"]
    for solver in ("LSODA", "BDF"):
        try:
            result = subprocess.run(
                command, input=json.dumps({**arguments, "solver": solver}),
                text=True, timeout=timeout,
            )
        except subprocess.TimeoutExpired:
            reason = f"timed out after {timeout:g} seconds"
        else:
            if result.returncode == 0:
                return
            if result.returncode < 0:
                reason = f"terminated by {signal.Signals(-result.returncode).name}"
            elif result.returncode == 2:
                reason = "all restarts failed"
            else:
                raise numeric_model_v3.FitFailed(f"Worker exited with status {result.returncode}")
        print(f"{arguments['source']} | {solver} worker {reason}", flush=True)
    raise numeric_model_v3.FitFailed("Both solver attempts failed")


def main():
    if sys.argv[1:] == ["--fit-worker"]:
        import faulthandler
        faulthandler.enable()
        try:
            numeric_model_v3.fit_competition_model_multiple_restarts(**json.load(sys.stdin))
        except numeric_model_v3.FitFailed as error:
            print(error, flush=True)
            return 2
        return 0

    parser = argparse.ArgumentParser(description="Run the OED replicator fitting batch.")
    parser.add_argument("--top-k", type=int, default=3)
    selection = parser.add_mutually_exclusive_group()
    selection.add_argument("--begin", type=int, default=0, help="Start at this vocabulary index")
    selection.add_argument("--lemma", help="Fit one lemma")
    parser.add_argument("--limit", type=int, help="Maximum number of eligible lemmas to attempt")
    parser.add_argument("--output-dir", default="output/oed_robust")
    parser.add_argument("--n-restarts", type=int, default=10)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--timeout", type=float, default=180, help="Seconds per solver attempt and lemma")
    parser.add_argument("--plot", action="store_true", help="Also save trajectory plots")
    args = parser.parse_args()
    if (args.top_k < 2 or args.begin < 0 or args.n_restarts < 1
            or (args.limit is not None and args.limit < 1)
            or not np.isfinite(args.timeout) or args.timeout <= 0):
        parser.error("Expected at least two senses, positive limits and a non-negative start index")
    if args.lemma is not None:
        data = load_data()
        if args.lemma not in data:
            parser.error(f"Lemma {args.lemma!r} was not found")
        if len(data[args.lemma]) != args.top_k:
            parser.error(f"Lemma {args.lemma!r} has {len(data[args.lemma])} senses")
    return int(run_whole_oed(**vars(args)) > 0)


if __name__ == "__main__":
    sys.exit(main())
