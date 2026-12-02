import numpy as np
import pandas as pd


def get_se_analytical(res):
    # function that takes the result from a least square residuals optimization and derives
    # standard error using the jacobian matrix: see https://www.youtube.com/watch?v=y6bCBQhwtKQ
    # jacobian matrix from the results (contains the first derivative of the ith residual with regard to the jth parameter
    jacobian = res.jac

    # the vector of residuals from the results
    residuals = res.fun

    # the number of observations (one residual for each)
    n = len(residuals)

    # the number of parameters
    n_parameters = jacobian.shape[1]

    # estimate the variance of the residuals --> mean sum of squared errors adjusted for degree of freedom
    residual_variance = np.sum(residuals ** 2) / (n - n_parameters)

    # estimate variance covariance matrix
    cov = residual_variance * np.linalg.inv(jacobian.T @ jacobian)

    # extract the standard errors as the square root of the diagonal
    se = np.sqrt(np.diag(cov))

    return (se)


def get_coefficient_names(langs, model_type):
    # turns the result of the optimization into a list with coefficient names
    if model_type == "replicator":
        coef_list = []
    else:
        coef_list = ["r_" + lang for lang in langs]

    for lang1 in langs:
        for lang2 in langs:
            coef_list.append(lang1 + "_" + lang2)

    return (coef_list)


def build_df(fit, estimated_params, langs, model_type):
    # takes the result of the fitted model, derives standard error and calculates 95% CI and adds coefficient names
    # returns a pandas dataframe
    ses = get_se_analytical(fit)
    df = pd.DataFrame({"est": estimated_params, "se": ses})

    df["lci"] = df.est - (1.96 * df.se)

    df["uci"] = df.est + (1.96 * df.se)

    df["coefs"] = get_coefficient_names(langs, model_type)

    return (df)
