"""Load saved perturbation experiments and visualize selected lemmas."""
import argparse
import json
from pathlib import Path
from urllib.parse import quote

from matplotlib import pyplot as plt
from src.visualization import perturbation_visualization


def load_perturbation_results(path, lemma=None):
    """Read an experiment JSON or directory; return {lemma: experiment}."""
    path = Path(path)
    files = sorted(path.glob('*.json')) if path.is_dir() else [path]
    results = {}
    for file in files:
        with file.open(encoding='utf-8') as stream:
            data = json.load(stream)
        name = data['meta']['lemma']
        if lemma is not None and name != lemma:
            continue
        if name in results:
            raise ValueError(f'Duplicate lemma: {name}')
        results[name] = data
    if not results:
        raise ValueError(f'No matching experiments in {path}')
    return results


def load_and_visualize_perturbation_results(path, lemma=None, future_years=200,
                                          save_dir=None, show=True):
    """Load experiments, plot them and optionally save the returned figures.

    Return {lemma: (compound, signs, fit_errors)}. No fitting is performed.
    """
    data = load_perturbation_results(path, lemma)
    figures = {}
    for name, result in data.items():
        plots = perturbation_visualization.visualize_perturbation_results(
            result, future_years=future_years)
        figures[name] = plots
        if save_dir is not None:
            destination = Path(save_dir)
            destination.mkdir(parents=True, exist_ok=True)
            for suffix, figure in zip(('compound', 'signs', 'fit_errors'), plots):
                figure.savefig(destination / f'{quote(name, safe="")}_{suffix}.png', dpi=180)
    if show:
        plt.show()
    return figures


def save_compound_plots(path, save_dir, lemma=None, future_years=200):
    """Export only the combined fit and matrix, closing each figure after saving."""
    results = load_perturbation_results(path, lemma)
    destination = Path(save_dir)
    destination.mkdir(parents=True, exist_ok=True)
    for index, (name, result) in enumerate(results.items(), start=1):
        figure, = perturbation_visualization.visualize_perturbation_results(
            result, future_years=future_years, compound_only=True,
        )
        try:
            figure.savefig(destination / f'{quote(name, safe="")}_compound.png', dpi=180)
        finally:
            plt.close(figure)
        if index % 25 == 0 or index == len(results):
            print(f"Saved {index}/{len(results)} combined plots to {destination}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('path', help='Experiment JSON or directory of JSON files')
    parser.add_argument('--lemma')
    parser.add_argument('--future-years', type=float, default=200)
    parser.add_argument('--save-dir')
    parser.add_argument('--no-show', action='store_true')
    parser.add_argument('--compound-only', action='store_true',
                        help='Save only the combined fit and matrix without opening windows')
    args = parser.parse_args()
    if args.compound_only:
        path = Path(args.path).resolve()
        default_destination = (path if path.is_dir() else path.parent).with_name('visualizations')
        save_compound_plots(path, args.save_dir or default_destination, args.lemma, args.future_years)
        return
    load_and_visualize_perturbation_results(
        args.path, args.lemma, future_years=args.future_years,
        save_dir=args.save_dir, show=not args.no_show)


if __name__ == '__main__':
    main()
