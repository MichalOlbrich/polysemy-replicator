from src.replicator_pipeline import statistics_tools, numeric_modeling, numeric_model_v2


def load_data():
    import pickle as p
    with open('data/prob_fitting_10.data', 'rb') as f:
        d = p.load(f)

    return d


def select_top_k_meanings(meanings, k, min_timepoints=10, condition="top_k", threshold=0.05):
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
from collections import Counter

def run_whole_oed(begin=0, save=True):
    data = load_data()
    oed = read_oed_word_list_file("data/poly_vocab.txt")

    oed = oed[begin:]

    counts = Counter()

    for lemma in oed:
        n_meanings = len(data[lemma])
        if n_meanings == 1:
            print(data[lemma])
            print(n_meanings)

        counts[n_meanings] += 1

    print("\nNumber of lemmas by number of meanings:")
    for n_meanings in sorted(counts):
        print(f"{n_meanings}: {counts[n_meanings]}")


def run_replicator_experiment(data, lemma, top_k=3, save=True):
    first_sense = next(iter(data[lemma]))
    years = data[lemma][first_sense]["x"]

    criterium = "threshold"
    # threshold = 0.10
    threshold = 0.05
    top_meanings, total_sum = select_top_k_meanings(data[lemma], k=top_k, condition=criterium, threshold=threshold)
    # top_meanings = select_top_k_meanings(data[lemma], k=top_k, condition="top_k", threshold=0.10)
    print("lemma", lemma)
    if len(top_meanings) != 2:
        print("skipping", lemma, " != 2 timelines")
        return {}
    else:
        print("top_meanings:", len(top_meanings), "total_sum", total_sum)

    return top_meanings



def count_all_lemmas_with_n_meanings(begin=0, top_k=3, save=True):
    data = load_data()
    oed = read_oed_word_list_file("data/poly_vocab.txt")

    oed = oed[begin:]
    cnt_k_meanings = 0
    for lemma in oed:
        has_n_meanings = run_selection_filter(data, lemma, top_k, save)
        cnt_k_meanings += has_n_meanings

    print("cnt_k_meanings", cnt_k_meanings)


def run_selection_filter(data, lemma, top_k=3, save=True):
    if len(data[lemma]) != top_k:
        return 0

    first_sense = next(iter(data[lemma]))
    years = data[lemma][first_sense]["x"]

    # top_k = min(len(data[lemma]), top_k)
    criterium = "threshold"
    # threshold = 0.10
    threshold = 0.001
    top_meanings, total_sum = select_top_k_meanings(data[lemma], k=top_k, min_timepoints = 0,  condition=criterium, threshold=threshold)

    # print("lemma", lemma)
    if len(top_meanings) != top_k:
        # print("skipping", lemma, top_k," != ",len(top_meanings))
        return 0
    else:
        if len(data[lemma]) != len(top_meanings):
            print(len(data[lemma]))
            print(lemma)
        # print("top_meanings:",lemma,  len(top_meanings), "total_sum", total_sum)
        return 1

