import numpy as np
from collections import defaultdict


def classify_payoff_matrix(A, eps=1e-9):
    """
    Classify payoff matrix according to sign patterns.
    Returns dictionary with counts of interaction types.
    """

    A = np.asarray(A)
    n = A.shape[0]

    counts = {"cooperation": 0,  # + +
              "competition": 0,  # - -
              "predation": 0,  # + -
              "neutralism": 0,  # 0 0
              "commensalism": 0,  # + 0
              "amensalism": 0  # - 0
              }

    for i in range(n):
        for j in range(i + 1, n):
            a = A[i, j]
            b = A[j, i]

            sa = 0 if abs(a) < eps else np.sign(a)
            sb = 0 if abs(b) < eps else np.sign(b)

            if sa > 0 and sb > 0:
                counts["cooperation"] += 1

            elif sa < 0 and sb < 0:
                counts["competition"] += 1

            elif sa * sb == -1:
                counts["predation"] += 1

            elif sa == 0 and sb == 0:
                counts["neutralism"] += 1

            elif (sa > 0 and sb == 0) or (sa == 0 and sb > 0):
                counts["commensalism"] += 1

            elif (sa < 0 and sb == 0) or (sa == 0 and sb < 0):
                counts["amensalism"] += 1

    return counts


def count_interactions(data, interaction_threshold=1e-9):
    total_counts = {"cooperation": 0, "competition": 0, "predation": 0, "neutralism": 0, "commensalism": 0,
        "amensalism": 0}

    for lemma, info in data.items():
        counts = classify_payoff_matrix(info["A"], eps=interaction_threshold)

        for interaction_type, count in counts.items():
            total_counts[interaction_type] += count

    total_interactions = sum(total_counts.values())

    proportions = {interaction_type: round(count / total_interactions, 3) for interaction_type, count in
        total_counts.items()}

    print(proportions)
