"""Adaptive Pearson on the Gaussian reference stream (ICASSP section 5.1).

The stream constants come from main_gaussian.py (Pearson / MMD). The 300-sample episodes
cannot fit B + L = 2n = 300 plus detection, so L = n/2 = 75. The model's fixed levels are in
experiments/run_adaptive.py.

Run:      python main_adaptive_gaussian.py
Results:  results/adaptive/runs/dev/gaussian/
"""

import numpy as np

from main_gaussian import (  # noqa: F401  (stream constants shared with the Pearson / MMD main)
    K_CONF, M, MAX_DELAY, MEANS, N, REG_LAMBDA, SEED, SEGMENT_LENGTH, SEQUENCE, STDS,
)

L = N // 2         # 75: 300-sample episodes cannot fit B + L = 2n
T_STAR = N         # time-uniform schedule offset


def make_stream():
    """(data, change points), drawn as main_gaussian.py draws them."""
    rng = np.random.RandomState(SEED)
    data = np.concatenate([rng.normal(MEANS[label - 1], STDS[label - 1], (SEGMENT_LENGTH, 1))
                           for label in SEQUENCE]).ravel()
    cps = list(range(SEGMENT_LENGTH, len(data), SEGMENT_LENGTH))
    return data, cps


if __name__ == '__main__':
    from experiments.run_adaptive import run_experiment
    run_experiment('gaussian')
