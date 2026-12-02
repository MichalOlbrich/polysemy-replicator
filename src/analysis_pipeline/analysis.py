import numpy as np

from src.parsers import json_loader
from src.replicator_pipeline.numeric_model_v2 import simulate_model
from src.visualization import replicator_plotter, latex_visualizer
from  src.analysis_pipeline import matrix_clasification, game_clasification


def load_and_analyze_payoff_matrices():
    # data_2_3 = json_loader.load_lemmas("output/oed/replicator_multi-restart-10_L2-0.01_zd-True_re-True_LSODA_threshold-0.1/data")
    # data_4_5 = json_loader.load_lemmas("output/oed/replicator_multi-restart-10_L2-0.05_zd-True_re-True_LSODA_threshold-0.1/data")
    # data_4_5 = json_loader.load_lemmas("output/oed/replicator_multi-restart-10_L2-0.01_zd-True_re-True_LSODA/data")
    # data = json_loader.load_lemmas("output/oed/replicator_multi-restart-10_L2-0.01_zd-True_re-True_LSODA/data")

    data_2_raw = json_loader.load_lemmas("output/oed/replicator_multi-restart-10_L2-0.01_zd-True_re-False_LSODA_threshold-0.05/data")
    data_3_raw = json_loader.load_lemmas("output/oed/replicator_multi-restart-10_L2-0.01_zd-True_re-False_LSODA_threshold-0.02/data")

    loss = 0.05
    # interaction_threshold = 1e-9
    interaction_threshold = 0.01
    # interaction_threshold = 0.001
    # interaction_threshold = 0.01
    clear_data_2 = {name: data for name, data in data_2_raw.items() if data["meta"]["sum"] > 0.999}
    print("clear_data_2", len(data_2_raw),">" ,len(clear_data_2))

    clear_data_2 = {name: data for name, data in clear_data_2.items() if data["meta"]["loss"] < loss}
    print("clear_data_2", len(data_2_raw),">" ,len(clear_data_2))


    clear_data_3 = {name: data for name, data in data_3_raw.items() if data["meta"]["sum"] > 0.999}
    print("clear_data_3", len(data_3_raw),">" ,len(clear_data_3))
    clear_data_3 = {name: data for name, data in clear_data_3.items() if data["meta"]["loss"] < loss}
    print("clear_data_3", len(data_3_raw) ,">", len(clear_data_3))

    analyze_types_of_interactions(clear_data_2, "data_2", interaction_threshold)
    # print("+" * 80)
    # game_clasification.cluster_games_by_type(clear_data_2, interaction_threshold)

    print("+" * 80)
    print("+" * 80)

    analyze_types_of_interactions(clear_data_3, "data_3", interaction_threshold)
    # print("+" * 80)
    game_clasification.cluster_games_by_type(clear_data_3, interaction_threshold)



def analyze_types_of_interactions(data , name , interaction_threshold= 0e-9):
    total_cnt = len(data)
    clusters = matrix_clasification.count_interactions(data, interaction_threshold )
