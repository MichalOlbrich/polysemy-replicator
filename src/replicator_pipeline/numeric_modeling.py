import numpy as np
import scipy.optimize
from scipy.integrate import odeint
from src.replicator_pipeline import diff_equations
from src.visualization import replicator_plotter


def loss_function(params, years, populations, model_type):
    # populations: list of lists, each inner list is a time series for one species
    # initial values for ODE
    y0 = [pop[0] for pop in populations]
    # time grid
    t = np.linspace(years[0], years[-1], num=len(years))
    # run ODE simulation
    output = odeint(diff_equations.diff_equation, y0, t, args=(params, model_type))
    # compute loss
    loss = 0.0
    for i in range(len(years)):
        for s in range(len(populations)):  # s = species index
            data_val = populations[s][i]
            model_val = output[i, s]
            loss += (data_val - model_val) ** 2

    return loss


def residuals_function(params, years, populations, model_type):
    # instead of calculating total loss, we supply a function that supplies a vector of residuals
    # initial language population
    y0 = [pop[0] for pop in populations]

    # time grid
    t = np.linspace(years[0], years[-1], num=len(years))

    # solve the differntial equation for the initial values and the given timeseries; 
    output = odeint(diff_equations.diff_equation, y0, t, args=(params, model_type))

    # vector to hold residuals 
    residuals = []

    # calculate the residuals (observed - predicted)
    for i in range(len(years)):
        for s in range(len(populations)):
            residuals.append((populations[s][i] - output[i, s]))

    return np.array(residuals)


def fit_competition_model(years, senses, model_type="replicator", vis=False, source="wiki", optimizer="lsq"):
    names = list(senses.keys())
    populations = [senses[name]["y"] for name in names]

    num_species = len(populations)

    if model_type == "basic_with_K":
        params0 = np.ones(2 * num_species + num_species * num_species)

    elif model_type in ("basic_without_K", "global_density_pairwise"):
        params0 = np.ones(num_species + num_species * num_species)

    elif model_type == "replicator":
        params0 = np.ones(num_species * num_species)

    else:
        raise ValueError(f"Unknown model_type: {model_type}")

    if optimizer == "lsq":
        results = scipy.optimize.least_squares(residuals_function, params0, args=(years, populations, model_type))
        params_fit = results.x
    elif optimizer == "f_min":
        results = scipy.optimize.fmin(loss_function, params0, args=(years, populations, model_type), disp=False)
        params_fit = results

    if vis:
        y0 = [pop[0] for pop in populations]
        t = np.linspace(years[0], years[-1], 1000)
        output = odeint(diff_equations.diff_equation, y0, t, args=(params_fit, model_type))

        replicator_plotter.pretty_plot(years, num_species, populations, t, output, names, source, optimizer, model_type)

    return results
