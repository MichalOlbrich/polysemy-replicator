import json
import numpy as np
from pathlib import Path
from tempfile import NamedTemporaryFile


def save_lemma(A, tr_rmse, y0_fit, senses, years, num_species, populations, total_sum, names, lemma, optimizer, model_type, lambda_l2,
        optimize_y0, zero_diagonal, relative_error, n_restarts, path="output/data",  best_restart = 0, total_restarts = 0,
        *, extra_meta=None):
    """
    Save full experiment state into a JSON file.
    """

    path = f"{path}/data"
    Path(path).mkdir(parents=True, exist_ok=True)

    A = np.round(np.asarray(A), 4).tolist()
    y0_fit = np.round(np.asarray(y0_fit), 4).tolist()
    years = np.round(np.asarray(years), 4).tolist()
    populations = np.round(np.asarray(populations), 4).tolist()
    proportions = {name: round(float(np.mean(populations[i])), 4) for i, name in enumerate(names)}


    data = {"meta": {"lemma": lemma, "optimizer": optimizer, "model_type": model_type, "num_species": num_species,
                     "lambda_l2": round(float(lambda_l2), 4), "optimize_y0": optimize_y0,
                     "zero_diagonal": zero_diagonal, "relative_error": relative_error, "n_restarts": n_restarts,
                     "train_rmse": round(float(tr_rmse), 4),
                     "best_restart": best_restart,
                     "total_restarts": total_restarts,
                     "sum": total_sum, },
            "names": names,
            "proportions": proportions,
            "A": A,
            "y0_fit": y0_fit,
            "senses": {name: {"definition": senses[name].get("definition", ""), } for name in names}, "years": years,
            "observed": populations, }

    filename = f"{lemma}_{model_type}_{optimizer}.json".replace(" ", "_")
    filename_tsv = f"_metadata_{model_type}_{optimizer}_L2-{lambda_l2}_n-restarts-{n_restarts}_zero-dig-{zero_diagonal}.tsv".replace(" ", "_")
    filepath = Path(path) / filename
    filepath_tsv = Path(path) / filename_tsv

    if extra_meta:
        data["meta"].update(extra_meta)
    with NamedTemporaryFile(mode="w", encoding="utf-8", dir=path, delete=False) as f:
        temporary_path = Path(f.name)
        try:
            json.dump(data, f, ensure_ascii=False, indent=2)
            f.close()
            temporary_path.replace(filepath)
        finally:
            temporary_path.unlink(missing_ok=True)

    with open(filepath_tsv, "a", encoding="utf-8") as f:
        row = (f"{lemma}\t"        
               f"{num_species}\t"
               f"{total_sum}\t"
               f"{float(tr_rmse):.4f}\t"
               f"{proportions}\t"
               f"{zero_diagonal}\n")
        f.write(row)
    return filepath
