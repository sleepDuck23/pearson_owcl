"""Adaptive Pearson with subsampling calibration (v2-SUB) on the Gaussian reference stream.

Same stream constants as the Pearson / MMD Gaussian experiment (compare config.stream_sha256).
The 300-sample episodes cannot fit B + L = 2n = 300 plus detection, so L = n/2 = 75.
The model and its fixed levels are in experiments/run_v2_sub.py.

Run:  python main_adaptive_sub_gaussian.py
Results: results/v2_sub_dev/gaussian/
"""

import numpy as np

N = 150
M = 40
K_CONF = 6
SEGMENT_LENGTH = 300
SEQUENCE = (1, 2, 3, 2, 1, 4)
MEANS = (0.0, 5.0, -4.0, 10.0)
STDS = (1.0, 1.0, 0.5, 2.0)
SEED = 42
REG_LAMBDA = 0.1
MAX_DELAY = M + K_CONF
L = N // 2         # 75: 300-sample episodes cannot fit B + L = 2n
T_STAR = N         # time-uniform schedule offset


def make_stream():
    rng = np.random.RandomState(SEED)
    data = np.concatenate([rng.normal(MEANS[label - 1], STDS[label - 1], (SEGMENT_LENGTH, 1))
                           for label in SEQUENCE]).ravel()
    cps = list(range(SEGMENT_LENGTH, len(data), SEGMENT_LENGTH))
    return data, cps


if __name__ == '__main__':
    from experiments.run_v2_sub import run_experiment
    run_experiment('gaussian')
