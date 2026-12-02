from pathlib import Path
from urllib.parse import quote

from matplotlib import pyplot as plt
import numpy as np

from src.parsers import json_loader
from src.perturbation_analysis.perturbation_results import load_perturbation_results
from src.replicator_pipeline.numeric_model_v2 import simulate_model
from src.visualization import replicator_plotter, latex_visualizer, latex_visualizer_sim, replicator_plotter, \
    phase_portrait, phase_portrait2
from src.analysis_pipeline import matrix_clasification


def save_baseline_phase_portrait(
        lemma, *, data_dir="output/perturb_rand_sample_10/data",
        output_dir="output/latex/3_senses", future_years=150):
    """Export the phase portrait of a saved three-sense perturbation experiment's baseline."""
    stem = quote(lemma, safe="")
    data = load_perturbation_results(Path(data_dir) / f"{stem}.json", lemma=lemma)[lemma]
    baseline = data["baseline"]
    if data["meta"]["model_type"] != "replicator" or not baseline["success"]:
        raise ValueError(f"Expected a successful replicator baseline for {lemma}")

    ax = phase_portrait.plot_phase_portrait_with_fit(
        baseline["A"], baseline["y0_fit"], data["years"], data["names"], lemma,
        future_years=future_years,
    )
    destination = Path(output_dir) / f"n-3_{stem}.pdf"
    try:
        destination.parent.mkdir(parents=True, exist_ok=True)
        ax.figure.savefig(destination, dpi=300, bbox_inches="tight")
    finally:
        plt.close(ax.figure)
    return destination


def load_and_visualize_payoff_matrices():
    # data = json_loader.load_lemmas("output/oed/replicator_multi-restart-10_L2-0.01_zd-True_re-False_LSODA_threshold-0.05/data")
    data = json_loader.load_lemmas("output/oed/replicator_multi-restart-10_L2-0.01_zd-True_re-False_LSODA_threshold-0.02/data")
    # data = json_loader.load_lemmas("output/oed/replicator_multi-restart-10_L2-0.05_zd-True_re-True_LSODA_threshold-0.1/data")
    # data = json_loader.load_lemmas("output/oed/replicator_multi-restart-10_L2-0.01_zd-True_re-True_LSODA/data")
    # data = json_loader.load_lemmas("output/oed/replicator_multi-restart-10_L2-0.01_zd-True_re-True_LSODA/data")
    # print(len(data))
    # print(data["bank"]["A"])
    # lemma = "accordingly" # 2 : -,0
    # lemma = "activity" # 2 :
    # lemma = "accord"  # 2 : +,+ : stabilni eqilib
    # lemma = "boy"  # 2 : +,+ : stabilni eqilib - dlouhodobe - pouzit
    # lemma = "acquire"  # 2 : -,- : jedna vyhrava  - pouzit
    # lemma = "agency"  # 2 : -,+ : jedna vyhrava - asi drasticky - pouzit
    # lemma = "absolute" # 3: periodic - mozna o neco lepsi - tlumene kmitani
    # lemma = "along" # 3 equilibrium
    # lemma = "apt" # 2 equilibrium, 1 - do nuly
    # lemma = "assume"
    # lemma = "assure" # wild rps
    # lemma = "awkward" #
    # lemma = "badly" #
    # lemma = "build" # wild
    # lemma = "burden" # wild kinda
    # lemma = "celebrate" # wild kinda
    # lemma = "consistent" # wild kinda
    # lemma = "disturb" # wild kinda
    # lemma = "nice" #
    # lemma = "appearance" #
    # lemma = "guy" #
    # lemma = "apart" #
    # lemma = "wait" # - guy/gay game
    # lemma = "closely" #
    # lemma = "compensation" #
    #################################################
    # Canonical: (-1, 1, -1, 1, -1, 1)
    # Lemmas: 0.21
    # lemma = "advocate" # dominance of one meaning
    # lemma = "apart" #
    # lemma = "clown" #
    # lemma = "absolute" #
    # lemma = "assumption" #
    # lemma = "climb"  # tlumenene oscilace - dva stabilni body - example, ! actually 4 senses
    # lemma = "hence"  #
    #################################################
    # Canonical: (-1, 1, 1, -1, 1, 1)
    # Lemmas: 0.15
    # lemma = "alarm"  # - 1 triangle equilibrium in the middle - example
    # lemma = "capacity"  # - 1 triangle equilibrium in the middle - example
    # lemma = "combination"  # - 1 triangle equilibrium - really close to a point
    #################################################
    # Canonical: (-1, 1, 1, 1, 1, 1)
    # Lemmas: 0.13
    # lemma = "park" # - sort of a line in the middle
    # lemma = "captain" # - 1 triangle equilibrium in the middle
    # lemma = "brother" #- 1 triangle equilibrium close to one point
    # lemma = "hour" #- 1 triangle equilibrium close to one point
    #################################################
    # Canonical: (-1, -1, -1, 1, 1, -1)
    # Lemmas: 0.12
    # lemma = "animal" # 1 endpoint on the point
    # lemma = "fox" # 1 endpoint on the point
    # lemma = "jacket" #  1 endpoint on the point
    #################################################
    # Canonical: (-1, 1, 1, -1, -1, 1)
    # Canonical:( 0,-1, 1,
    #             1, 0,-1,
    #            -1, 1, 0)
    # Lemmas: 0.10 -rps
    # lemma = "affair"  # oscilations - diverging all over the place - on the lines
    # lemma = "ahead"  # converging to one equilibrium
    # lemma = "choice"  #oscilations - diverging all over the place - mostly on the 1 line
    # lemma = "frank"  #oscilations - converging to one equilibrium - 4 senses
    #################################################
    # Canonical: (1, 1, 1, 1, 1, 1)
    # Lemmas: 0.03
    # lemma = "alert" # 4
    # lemma = "bird" # boring lines
    # lemma = "proof" #
    # Canonical: (-1, -1, -1, -1, -1, -1)
    # Lemmas: 0.01
    # lemma = "appropriate"  # - to one of three points - depends on p.p.
    # lemma = "aspect"  # - to one of three points - depends on p.p.
    # lemma = "baby"  # - explodes in the future
#     == == == == == == == == == == == == ==  == == == == Canonical: (-1, -1, 1, -1, 1, 1)
#     Lemmas: 0.01
#     Variants:
#     (-1, -1, 1, -1, 1, 1)
#     0.00[]
#     (-1, -1, 1, 1, 1, -1)
#     0.00['gay']
#     (-1, 1, 1, 1, -1, -1)
#     0.00[]
#     (1, -1, -1, -1, 1, 1)
#     0.00[]
#     (1, 1, -1, -1, -1, 1)
#     0.00['guy', 'sun', 'wait']
#     (1, 1, -1, 1, -1, -1)
#     0.00[]
# == == == == == == == == == == == == == == == == == == == == == == == == == == == == == ==
    # lemma = "guy" # 4
    lemma = "modest"

    A_fit = data[lemma]["A"]
    y0_fit = data[lemma]["y0_fit"]
    populations = data[lemma]["observed"]
    years = data[lemma]["years"]
    senses = data[lemma]["senses"]
    names = data[lemma]["names"]
    loss = data[lemma]["meta"]["loss"]
    N = data[lemma]["meta"]["num_species"]
    #
    # visualize_payoff_matrix_latex_sim(A_fit, y0_fit, lemma,populations, years, senses, loss, N, names, model_type="replicator")
    visualize_payoff_matrix_latex(A_fit, y0_fit, lemma, populations, years, senses, loss, N, names,
                                  model_type="replicator")

    # visualize_payoff_matrix_sim(A_fit, y0_fit, lemma, populations, years, senses, loss, N, names, model_type="replicator")


def visualize_payoff_matrix_sim(A_fit, y0_fit, lemma, populations, years, senses, loss, N, names,
        model_type="replicator"):
    # print(A_fit)
    if y0_fit is None:
        y0_fit = np.array([pop[0] for pop in populations])

    future_years = 500
    total_years = years[-1] - years[0] + future_years
    t_dense = np.linspace(years[0], years[-1] + future_years, total_years * 5)
    # a = 0.03
    # A_fit = [[0.0, a, -a], [-a, 0.0, a], [a, -a, 0.0]]
    # A_fit = [[0.0, -a, -a], [-a, 0.0, a], [a, -a, 0.0]]
    A_fit = np.array(A_fit)
    output_dense = simulate_model(t_dense, y0_fit, A_fit, model_type, )
    # A, loss, senses, years, num_species, populations, total_sum, t, output, names, source="",
    replicator_plotter.pretty_plot_compound(A_fit, loss, senses, years, N, populations, 1, t_dense, output_dense, names,
                                            lemma, "lsq", f"{model_type}_v2_L2-{0}_zd-{True}_re-{True}", )

    phase_portrait.plot_phase_portrait(A_fit, model_type="replicator", resolution=10, trajectories=50,
                                       T=future_years + 180, ax=None, names=names, lemma=lemma,
                                       save=False)  # phase_portrait2.plot_phase_portrait(A_fit, trajectories=None, names=names, lemma=lemma, loss=loss, model="replicator",  # random_trajectories=10, T=300, resolution=9, )


def visualize_payoff_matrix_latex(A_fit, y0_fit, lemma, populations, years, senses, loss, N, names,
        model_type="replicator"):
    # print(A_fit)
    if y0_fit is None:
        y0_fit = np.array([pop[0] for pop in populations])

    # t_dense = np.linspace(years[0], years[-1], 1000, )
    future_years = 100
    t_dense = np.linspace(years[0], years[-1] + future_years, 1000 + 5 * future_years, )
    # a = 0.03
    # A_fit = [[0.0, a, -a], [-a, 0.0, a], [a, -a, 0.0]]
    # A_fit = [[0.0, -a, -a], [-a, 0.0, a], [a, -a, 0.0]]
    # A_fit = [[0.0, 0.0042], [0.1, 0.0]]
    A_fit = np.array(A_fit)
    output_dense = simulate_model(t_dense, y0_fit, A_fit, model_type, )
    # A, loss, senses, years, num_species, populations, total_sum, t, output, names, source="",
    latex_visualizer.pretty_plot_compound(A_fit, loss, senses, years, N, populations, 1, t_dense, output_dense, names,
                                          lemma, "lsq", f"{model_type}_v2_L2-{0}_zd-{True}_re-{True}", )

    phase_portrait.plot_phase_portrait(A_fit, model_type="replicator", resolution=10, trajectories=50,
                                       T=future_years + 1000, ax=None, names=names, lemma=lemma, save=True)


def visualize_payoff_matrix_latex_sim(A_fit, y0_fit, lemma, populations, years, senses, loss, N, names,
        model_type="replicator"):
    # print(A_fit)
    if y0_fit is None:
        y0_fit = np.array([pop[0] for pop in populations])

    # t_dense = np.linspace(years[0], years[-1], 1000, )
    future_years = 0
    t_dense = np.linspace(years[0], years[-1] + future_years, 1000 + 5 * future_years, )
    a = 0.08
    A_fit = [[0.0, a, -a], [-a, 0.0, a], [a, -a, 0.0]]
    # A_fit = [[0.0, -a, -a], [-a, 0.0, a], [a, -a, 0.0]]
    # A_fit = [[0.0, 0.0042], [0.1, 0.0]]
    A_fit = np.array(A_fit)
    output_dense = simulate_model(t_dense, y0_fit, A_fit, model_type, )
    # A, loss, senses, years, num_species, populations, total_sum, t, output, names, source="",
    latex_visualizer_sim.pretty_plot_compound(A_fit, loss, senses, years, N, populations, 1, t_dense, output_dense,
                                              names, lemma, "lsq", f"{model_type}_v2_L2-{0}_zd-{True}_re-{True}", )
