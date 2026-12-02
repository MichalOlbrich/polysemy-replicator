import numpy as np
from itertools import count, permutations, product
from collections import defaultdict
from pathlib import Path
from string import ascii_lowercase

from src.perturbation_analysis.uncertainty import wilson_interval


def convert_matrix_to_game_type(A, interaction_threshold=0.0):
    """Convert payoff matrix to sign matrix (-1, 0, 1).

    Values with absolute magnitude below interaction_threshold
    are treated as zero.
    """
    A = np.asarray(A)

    sign_matrix = np.zeros_like(A, dtype=int)

    sign_matrix[A > interaction_threshold] = 1
    sign_matrix[A < -interaction_threshold] = -1

    return sign_matrix


def canonical_game_type(A, interaction_threshold=0.0):
    """
    Returns
    -------
    canonical : tuple
        Canonical representation.
    variants : set
        Set of all equivalent representations under permutation.
    variant : tuple
        Original representation before canonicalization.
    """
    A = convert_matrix_to_game_type(
        A,
        interaction_threshold=interaction_threshold
    )

    n = A.shape[0]
    mask = ~np.eye(n, dtype=bool)

    variants = set()

    for perm in permutations(range(n)):
        B = A[np.ix_(perm, perm)]
        variants.add(tuple(B[mask]))

    canonical = min(variants)

    # original (non-canonical) representation
    variant = tuple(A[mask])

    return canonical, variants, variant


def cluster_games_by_type(data, interaction_threshold=0.0):
    game_type_dict = {}

    for lemma, info in data.items():
        canonical, variants, variant = canonical_game_type(
            info["A"],
            interaction_threshold=interaction_threshold
        )

        if canonical not in game_type_dict:
            game_type_dict[canonical] = {
                "lemmas": [],
                "variants": {
                    v: [] for v in variants
                },
            }

        game_type_dict[canonical]["lemmas"].append(lemma)
        game_type_dict[canonical]["variants"][variant].append(lemma)

    print(f"Found {len(game_type_dict)} unique game types.")

    total_len = len(data)

    for canonical, info in sorted(
            game_type_dict.items(),
            key=lambda x: len(x[1]["lemmas"]),
            reverse=True):

        print("=" * 60)
        print("Canonical:", canonical)
        print(f"Lemmas: {(len(info['lemmas']) / total_len):.2f}")
        print("Variants:")

        for v, l in sorted(info["variants"].items()):
            print(f" {v}\t{(len(l) / total_len):.2f}\t{sorted(l)}")

    print("*" * 60)

    for canonical, info in sorted(
            game_type_dict.items(),
            key=lambda x: len(x[1]["lemmas"]),
            reverse=True):

        print(f"{canonical}\t&\t{100*(len(info['lemmas']) / total_len):.1f} %")

    return game_type_dict


def save_three_sense_tables(game_types, output_dir):
    """Export observed game shares, with an optional interval column."""
    ranked = sorted(game_types.items(), key=lambda item: len(item[1]["lemmas"]), reverse=True)
    total = sum(len(info["lemmas"]) for _, info in ranked)
    labels = ("".join(chars) for length in count(1) for chars in product(ascii_lowercase, repeat=length))
    rows = []
    for index, ((canonical, info), label) in enumerate(zip(ranked, labels)):
        if len(canonical) != 6:
            raise ValueError("Expected a three-sense game type with six off-diagonal signs")
        signs = iter(canonical)
        symbols = {-1: "-", 0: "0", 1: "+"}
        flattened = [symbols[0 if i == j else next(signs)] for i in range(3) for j in range(3)]
        aligned = [rf"\mathord{{\makebox[0.8em]{{\ensuremath{{{sign}}}}}}}" for sign in flattened]
        n_lemmas = len(info["lemmas"])
        proportion = n_lemmas / total
        share = rf"{100 * proportion:.1f}\%"
        if index < 5:
            share = rf"\textbf{{{share}}}"
        lower, upper = wilson_interval(n_lemmas, total)
        below = f"{100 * (proportion - lower):.1f}"
        above = f"{100 * (upper - proportion):.1f}"
        interval = rf"$[\pm {above}]$" if below == above else rf"$[-{below}, +{above}]$"
        rows.append((f"$({', '.join(aligned)})$", f"({label})", share, interval))

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    header = (r"\textbf{\makecell{Canonical\\game type}} & \textbf{Label} & "
              r"\textbf{\makecell{Relative\\proportion}}")
    caption = ("Canonical representations (row-by-row flattened matrices) of game types "
               "based on sign analysis for lemmas with three senses.")
    for with_intervals in (False, True):
        suffix = "_ci" if with_intervals else ""
        extra_header = r" & \textbf{95\% CI (pp)}" if with_intervals else ""
        extra_caption = (
            rf" The intervals are pointwise 95\% Wilson confidence intervals "
            rf"for each type among the {total} selected lemmas, expressed as deviations "
            rf"from the estimated proportion in percentage points."
            if with_intervals else ""
        )
        columns = "lccc" if with_intervals else "lcc"
        lines = [
            r"\begin{table}",
            r"  \centering",
            rf"\begin{{tabular}}{{{columns}}}",
            r"\toprule",
            header + extra_header + r" \\",
            r"\midrule",
            *(" & ".join(row if with_intervals else row[:3]) + r" \\" for row in rows),
            r"\bottomrule",
            r"\end{tabular}",
            rf"  \caption{{{caption}{extra_caption}}}",
            rf"  \label{{tab:3x3_games{suffix}}}",
            r"\end{table}",
        ]
        path = output_dir / f"3x3_games{suffix}.tex"
        path.write_text("\n".join(lines) + "\n", encoding="utf-8")
        print(f"Saved {path}")
