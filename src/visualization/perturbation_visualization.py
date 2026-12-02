"""Plot fitted perturbation trajectories, coefficient ranges and sign stability."""
import numpy as np
from matplotlib import pyplot as plt
from matplotlib.colors import LinearSegmentedColormap

from src.replicator_pipeline.numeric_model_v2 import simulate_model
from src.perturbation_analysis.uncertainty import summarize_runs


def visualize_perturbation_results(data, future_years=200, *, compound_only=False):
    """Return the combined figure, followed by diagnostics when requested."""
    if not np.isfinite(future_years) or future_years < 0:
        raise ValueError('future_years must be finite and nonnegative')
    meta = data['meta']
    if meta.get('schema_version') != 1:
        raise ValueError('Expected perturbation schema_version=1')
    names = data['names']
    n = len(names)
    runs = [run for run in data['perturbations'] if run['success']]
    if not runs:
        raise ValueError('No successful perturbation fits to visualize')
    confidence = meta['confidence']
    alpha = (1-confidence)/2
    baseline = data['baseline']
    summary = summarize_runs(data['perturbations'], baseline, confidence,
                             meta['zero_threshold'], meta['zero_diagonal'])
    matrices = np.asarray([run['A'] for run in runs], dtype=float)
    if matrices.shape != (len(runs), n, n) or not np.isfinite(matrices).all():
        raise ValueError('Invalid fitted matrix dimensions or values')
    median = np.median(matrices, axis=0)
    label = f"{meta['lemma']} — {len(runs)}/{len(data['perturbations'])} successful perturbations"
    levels = f'{100*confidence:g}%'
    fig_matrix = plt.figure(figsize=(14, max(5.5, 2.5*n)))
    grid = fig_matrix.add_gridspec(1, 2, width_ratios=[2.5, 1.5], wspace=.4)
    ax_trajectory = fig_matrix.add_subplot(grid[0, 0])
    ax = fig_matrix.add_subplot(grid[0, 1])
    cmap = LinearSegmentedColormap.from_list('red_white_green', ['red', 'white', 'green'])
    limit = max(float(np.abs(matrices).max()), 1e-12)
    im = ax.imshow(median, cmap=cmap, vmin=-limit, vmax=limit)
    fig_matrix.colorbar(im, ax=ax, label='Median coefficient')
    for item in summary['coefficients']:
        i, j = item['row'], item['column']
        low, high = item['empirical_interval']
        text = '0\n(fixed)' if item['fixed'] else f"{item['median']:.3g}\n[{low:.3g}, {high:.3g}]"
        if not item['fixed'] and baseline['success']:
            text += f"\nbase {baseline['A'][i][j]:.3g}"
        ax.text(j, i, text, ha='center', va='center', fontsize=8,
                color='black')
    ax.set(xticks=range(n), yticks=range(n), xticklabels=names, yticklabels=names,
           title=f'Interaction matrix A\nMedian and {levels} empirical ranges')
    plt.setp(ax.get_xticklabels(), rotation=90, fontsize=8)
    ax.title.set_fontsize(11)

    years = np.asarray(data['years'], dtype=float)
    observed = np.asarray(data['observed'], dtype=float)
    train_years = np.asarray(data['train_years'], dtype=float)
    if observed.shape != (n, len(years)):
        raise ValueError('Observed trajectory dimensions do not match names/years')
    dense = np.unique(np.r_[np.linspace(years[0], years[-1]+future_years, max(600, int((years[-1] + future_years - years[0])*5) + 1)), years, train_years])
    predictions, rmse, failures = [], [], []
    for run in runs:
        try:
            prediction = simulate_model(dense, run['y0_fit'], np.asarray(run['A']), meta['model_type'])
            if prediction.shape != (len(dense), n) or not np.isfinite(prediction).all():
                raise ValueError('Invalid simulated trajectory')
        except (ValueError, RuntimeError) as error:
            failures.append(str(error))
            continue
        predictions.append(prediction)
        if not compound_only:
            fitted_train = prediction[np.searchsorted(dense, train_years)]
            rmse.append(float(np.sqrt(np.mean((fitted_train-observed[:, :len(train_years)].T)**2))))
    if not predictions:
        raise ValueError(f'All trajectory simulations failed: {failures}')
    predictions = np.asarray(predictions)
    low, center, high = np.quantile(predictions, [alpha, .5, 1-alpha], axis=0)
    reference = None
    if baseline['success']:
        reference = simulate_model(dense, baseline['y0_fit'], np.asarray(baseline['A']), meta['model_type'])
    markers = ['o', 's', '^', 'D', 'v', 'P', 'X', '*', '<', '>']
    ax = ax_trajectory
    train_size = len(train_years)
    for i, name in enumerate(names):
        color = f'C{i}'
        definition = data['senses'][name].get('definition', '')
        sense_label = f'[{observed[i].mean():.3f}] {name}: {definition}'
        ax.plot(dense, predictions[:, :, i].T, color=color, alpha=.10, lw=.6)
        ax.fill_between(dense, low[:, i], high[:, i], color=color, alpha=.2)
        curve = reference[:, i] if reference is not None else center[:, i]
        # Solid training fit, dotted held-out period, dashed extrapolation.
        for mask, style in [(dense <= train_years[-1], '-'),
                            ((dense >= train_years[-1]) & (dense <= years[-1]), ':'),
                            (dense >= years[-1], '--')]:
            ax.plot(dense[mask], curve[mask], color=color, linewidth=2, linestyle=style)
        marker = markers[i % len(markers)]
        ax.scatter(years[:train_size], observed[i, :train_size], color=color,
                   edgecolor='black', linewidth=.5, s=40, alpha=.8,
                   marker=marker, label=sense_label, zorder=3)
        ax.scatter(years[train_size:], observed[i, train_size:], facecolor='none',
                   edgecolor=color, linewidth=1, s=40, marker=marker, zorder=3)
    ax.set(xlabel='time', ylabel='frequency', ylim=(0, 1),
           xlim=(min(1810, years[0]-5), dense[-1]))
    if future_years > 0:
        ax.axvline(years[-1], color='gray', linestyle=':', linewidth=1)
    ax.grid(True, alpha=.3)
    ax.legend(loc='upper center', bbox_to_anchor=(.5, -.20), fontsize=8, frameon=True)
    rmse_text = f"{baseline['train_rmse']:.4f}" if baseline['success'] else 'unavailable'
    fig_matrix.suptitle(f"{meta['model_type']} | {meta['lemma']} | {meta['optimizer']} | "
                        f"tRMSE: {rmse_text} | total_sum: {meta['sum']:.4f}\n"
                        f"{len(runs)}/{len(data['perturbations'])} successful fits; "
                        f"{len(predictions)} simulated, {len(failures)} simulation failures", fontsize=11)
    fig_matrix.text(.5, .02, f"Lines: {'baseline' if reference is not None else 'perturbation median'}; "
                    f"shading: {levels} pointwise perturbation range (not a prediction interval). "
                    "Matrix: median [empirical range], base = baseline.", ha='center', fontsize=8)
    fig_matrix.subplots_adjust(bottom=.30, top=.86)
    if compound_only:
        return (fig_matrix,)

    fig_signs = plot_sign_frequencies(summary, label, levels, meta['zero_threshold'])
    fig_fits, ax_error = plt.subplots(figsize=(8, 3), layout='constrained')
    ax_error.hist(rmse, bins=min(12, max(1, len(rmse)//2)), color='tab:blue', alpha=.7)
    if baseline['success']:
        ax_error.axvline(baseline['train_rmse'], color='black', ls='--', label='Baseline RMSE')
        ax_error.legend()
    ax_error.set(xlabel='RMSE against ORIGINAL training observations', ylabel='Fits')
    fig_fits.suptitle(f'{label}\nSensitivity of fitted trajectories, not prediction intervals; '
                      f'{len(predictions)} simulated, {len(failures)} simulation failures')
    return fig_matrix, fig_signs, fig_fits


def plot_sign_frequencies(summary, label, levels, zero_threshold):
    free = [item for item in summary['coefficients'] if not item['fixed']]
    figure, ax = plt.subplots(figsize=(9, max(3, len(free)*.9)), layout='constrained')
    for category, color, offset in [('negative', 'tab:blue', -.2), ('zero', 'gray', 0), ('positive', 'tab:red', .2)]:
        for index, item in enumerate(free):
            frequency = item['sign_frequencies'][category]
            low, high = frequency['wilson_interval']
            y = index + offset
            ax.plot([low, high], [y, y], color=color, lw=2,
                    label=category if index == 0 else None)
            ax.plot(frequency['proportion'], y, 'o', color=color)
    ax.set(xlim=(-.02, 1.02), yticks=range(len(free)),
           yticklabels=[f"A[{item['row']+1},{item['column']+1}]" for item in free],
           xlabel='Sign frequency among successful fits',
           title=f"{label}\n{levels} marginal Wilson intervals; |A| ≤ {zero_threshold:g} counts as zero")
    ax.legend(loc='best')
    ax.title.set_fontsize(11)
    ax.grid(axis='x', alpha=.25)
    return figure

