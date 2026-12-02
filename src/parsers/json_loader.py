from pathlib import Path
import json


def load_lemmas(path):
    """
    Load all JSON files from a directory.

    Returns
    -------
    dict
        {lemma: json_data}
    """
    result = {}

    for filepath in Path(path).glob("*.json"):
        with open(filepath, "r", encoding="utf-8") as f:
            data = json.load(f)

        lemma = data.get("meta", {}).get("lemma", filepath.stem)
        result[lemma] = data

    return result