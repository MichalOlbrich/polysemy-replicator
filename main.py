from src.replicator_pipeline import replicator_experiment
from src.analysis_pipeline import analysis, result_visualization, data_statistics, analysis_revised

# data = replicator_experiment.load_data()
# replicator_experiment.run_replicator_experiment(data, "ancient", top_k=3, save=False)

# replicator_experiment.run_whole_oed(begin=0, top_k=2, save=True, compute=True)
# replicator_experiment.run_whole_oed(begin=1490, top_k=3, save=True, compute=True)
# replicator_experiment.run_whole_oed(begin=0, top_k=3, seed=0, plot=False)

# data_statistics.run_whole_oed(begin=0, save=True)
# data_statistics.count_all_lemmas_with_n_meanings(begin=0,top_k=2, save=True)

# from src.visualization import visualize
# import pickle as p
# with open('data/prob_fitting_10.data', 'rb') as f:
#     d = p.load(f)  # load the sense modeling data
#
#     word = "gay"
#     if word not in d or not d[word]:
#         print(word, 'not in the vocabulary.')
#     else:
#         visualize.track_sense(word,d)

analysis_revised.load_and_analyze_payoff_matrices()
result_visualization.load_and_visualize_payoff_matrices()

# from src.analysis_pipeline import interaction_confidence_intervals
# interaction_confidence_intervals.run_analysis(zero_threshold=0.001)

# from src.perturbation_analysis import perturbation_results
#

# perturbation_results.load_and_visualize_perturbation_results(
#     "output/perturbation_analysis/data",
#     lemma="accept",
# )

# perturbation_results.save_compound_plots(
#     "output/pertubation_analysis/data",
#     "output/pertubation_analysis/visualizations",
# )

# from src.perturbation_analysis import sign_agreement
# sign_agreement.run_analysis("output/perturb_rand_sample_10/data", n_senses=3, rmse_limit=0.05)

# from src.perturbation_analysis import random_sample
# random_sample.run_experiment()
