"""Run perturbation analysis on a stratified random sample of fitted lemmas."""

from dataclasses import asdict
import json
from pathlib import Path
from urllib.parse import quote

import numpy as np

from src.analysis_pipeline.interaction_summary import DEFAULT_DATA_DIR
from src.parsers.json_loader import load_lemmas
from src.perturbation_analysis import pipeline


def select_lemmas(reference, rmse_limit, seed, extend=False):
    groups = {2: [], 3: []}
    for lemma in sorted(reference):
        meta = reference[lemma]["meta"]
        n_senses = meta["num_species"]
        rmse = meta.get("train_rmse")
        if n_senses in groups and rmse is not None and rmse < rmse_limit:
            groups[n_senses].append(lemma)

    rng = np.random.default_rng(seed)
    selection = {}
    for n_senses, candidates in groups.items():
        if not candidates:
            raise ValueError(f"No {n_senses}-sense lemmas with training RMSE < {rmse_limit:g}")
        # Round 10% to the nearest whole lemma, rounding halves up.
        n_selected = (len(candidates) + 5) // 10
        lemmas = rng.choice(candidates, size=n_selected, replace=False)
        selection[str(n_senses)] = {
            "n_eligible": len(candidates),
            "lemmas": sorted(lemmas.tolist()),
        }

    if extend:
        # Finish the original draw for both groups before drawing more lemmas.
        for n_senses, candidates in groups.items():
            group = selection[str(n_senses)]
            selected = set(group["lemmas"])
            remaining = [lemma for lemma in candidates if lemma not in selected]
            additional = rng.choice(remaining, size=len(selected), replace=False)
            group["lemmas"] = sorted(group["lemmas"] + additional.tolist())

    return selection


def run_experiment(reference_dir=DEFAULT_DATA_DIR, output="output/perturb_rand_sample_10",
                   rmse_limit=0.05, seed=42, config=pipeline.Config()):
    reference = load_lemmas(reference_dir)
    selection = select_lemmas(reference, rmse_limit, seed, extend=True)
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)

    manifest = {
        "reference_dir": str(Path(reference_dir).resolve()),
        "rmse_limit": rmse_limit,
        "fraction": 0.20,
        "seed": seed,
        "config": asdict(config),
        "groups": selection,
    }
    manifest_path = output / "sample.json"
    if manifest_path.exists():
        saved_manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        # The same reference data can be synced to a different project path.
        manifest["reference_dir"] = saved_manifest.get("reference_dir", manifest["reference_dir"])
        if saved_manifest != manifest:
            original_manifest = manifest.copy()
            original_manifest["fraction"] = 0.10
            original_manifest["groups"] = select_lemmas(reference, rmse_limit, seed)
            if saved_manifest != original_manifest:
                raise ValueError(f"Existing sample or configuration differs in {manifest_path}")
    else:
        if any((output / "data").glob("*.json")):
            raise ValueError(f"Existing results have no sample manifest in {output}")
        saved_manifest = None

    if saved_manifest != manifest:
        temporary_path = manifest_path.with_suffix(".json.tmp")
        temporary_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n",
                                  encoding="utf-8")
        temporary_path.replace(manifest_path)

    for n_senses in (2, 3):
        group = selection[str(n_senses)]
        lemmas = group["lemmas"]
        pending = []
        for lemma in lemmas:
            path = output / "data" / (quote(lemma, safe="") + ".json")
            if not path.is_file():
                pending.append(lemma)

        print(f"{n_senses} senses: {len(lemmas)}/{group['n_eligible']} sampled, "
              f"{len(pending)} pending.", flush=True)
        if pending:
            paths = pipeline.run_whole_oed(top_k=n_senses, lemmas=pending, output=output,
                                           threshold=0.001, config=config)
            if len(paths) != len(pending):
                written = {path.name for path in paths}
                missing = [lemma for lemma in pending if quote(lemma, safe="") + ".json" not in written]
                raise ValueError(f"No perturbation results for {n_senses}-sense lemmas: {missing}")
        print(f"{n_senses} senses: all {len(lemmas)} result files saved.", flush=True)

    return manifest


if __name__ == "__main__":
    run_experiment()
