import matplotlib.pyplot as plt
import numpy as np


def plot_rmse_distribution(data, bins=30, title=None):
    rmse_values = np.array(
        [info["meta"]["train_rmse"] for info in data.values()],
        dtype=float,
    )

    # Vynecháme NaN a nekonečné hodnoty.
    rmse_values = rmse_values[np.isfinite(rmse_values)]
    if rmse_values.size == 0:
        raise ValueError("No finite training RMSE values in the data.")

    mean_rmse = float(rmse_values.mean())

    fig, ax = plt.subplots(figsize=(8, 4))
    ax.hist(rmse_values, bins=bins, color="tab:blue", edgecolor="white")
    ax.axvline(
        mean_rmse,
        color="tab:red",
        linestyle="--",
        label=f"Mean = {mean_rmse:.4g}",
    )
    ax.set(
        xlabel="Training RMSE",
        ylabel="Number of lemmas",
        title=title or f"Training RMSE distribution (n = {rmse_values.size})",
    )
    ax.legend()
    fig.tight_layout()

    return mean_rmse, ax