import numpy as np
from matplotlib import pyplot as plt

from src.parsers import json_loader
from src.replicator_pipeline.numeric_model_v2 import simulate_model
from src.visualization import replicator_plotter, latex_visualizer
from src.analysis_pipeline import matrix_clasification, game_clasification, rmse_module, paoff_matrix_analysis


def filter_out_low_proportions(data_in, threshold=0.001):
    filtered_data = {lemma: info for lemma, info in data_in.items() if
                     all(info["proportions"][sense] >= threshold for sense in info["names"])}
    print(f"proportions >= {threshold:g}: {len(data_in)} > {len(filtered_data)}")
    return filtered_data


def filter_only_low_proportions(data_in, threshold=0.001):
    filtered_data = {lemma: info for lemma, info in data_in.items() if
        any(info["proportions"][sense] < threshold for sense in info["names"])}

    print(f"proportions < {threshold:g}: {len(data_in)} > {len(filtered_data)}")
    return filtered_data


def filter_out_params(data_in, train_rmse, overall_sum):
    clear_data = {name: data for name, data in data_in.items() if data["meta"]["sum"] >= overall_sum}
    print("overall_sum", overall_sum, ":", len(data_in), ">", len(clear_data))

    clear_data2 = {name: data for name, data in clear_data.items() if data["meta"]["train_rmse"] < train_rmse}
    print("train_rmse", train_rmse, ":", len(clear_data), ">", len(clear_data2), )
    return clear_data2


def load_and_analyze_payoff_matrices():
    data_raw = json_loader.load_lemmas(
        "output/oed_revised2/replicator_multi-restart-10_L2-0.01_zd-True_re-False_LSODA_threshold-0.001/data")

    train_rmse = 0.05
    zero_threshold = 0.0001
    proportion_threshold = 0.01
    overall_sum = 0.999

    data_2_raw = {name: data for name, data in data_raw.items() if data["meta"]["num_species"] == 2}
    data_3_raw = {name: data for name, data in data_raw.items() if data["meta"]["num_species"] == 3}
    print("data_2_raw: ", len(data_2_raw))
    print("data_3_raw: ", len(data_3_raw))

    data_2_clean = filter_out_params(data_2_raw, train_rmse, overall_sum)
    data_3_clean = filter_out_params(data_3_raw, train_rmse, overall_sum)

    analyze_types_of_interactions(data_2_clean, "data_2", zero_threshold)
    print("+" * 80)
    print("+" * 80)

    analyze_types_of_interactions(data_3_clean, "data_3", zero_threshold)
    print("+" * 80)
    print("+" * 80)
    train_rmse = 0.05
    data_2_clean = filter_out_params(data_2_raw, train_rmse, overall_sum)
    data_3_clean = filter_out_params(data_3_raw, train_rmse, overall_sum)
    analyze_types_of_interactions(data_2_clean, "data_2", zero_threshold)
    print("+" * 80)
    print("+" * 80)

    analyze_types_of_interactions(data_3_clean, "data_3", zero_threshold)
    print("+" * 80)
    print("+" * 80)

    mean_2, _ = rmse_module.plot_rmse_distribution(data_2_raw, title="Lemmas with 2 senses")
    mean_3, _ = rmse_module.plot_rmse_distribution(data_3_raw, title="Lemmas with 3 senses")
    print(f"Mean training RMSE for lemmas with 2 senses = {mean_2:.4g}")
    print(f"Mean training RMSE for lemmas with 3 senses = {mean_3:.4g}")  # plt.show()

    paoff_matrix_analysis.plot_coefficient_distribution(data_2_clean, title="Lemmas with 2 senses")
    paoff_matrix_analysis.plot_coefficient_distribution(data_3_clean, title="Lemmas with 3 senses")
    # plt.show()

    game_types = game_clasification.cluster_games_by_type(data_3_clean, interaction_threshold=zero_threshold)
    game_clasification.save_three_sense_tables(game_types, "output/latex/3_senses")

def analyze_types_of_interactions(data, name, interaction_threshold=0e-9):
    total_cnt = len(data)
    clusters = matrix_clasification.count_interactions(data, interaction_threshold)
