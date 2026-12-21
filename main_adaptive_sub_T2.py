"""Adaptive Pearson with subsampling calibration (v2-SUB) on ICASSP section 5.2, T2: 4 regimes with different variances.

The stream constants equal main_T2.py's (Pearson / MMD), so both pipelines see the same
observations for each seed (compare config.stream_sha256). The model and its fixed levels are
in experiments/run_v2_sub.py.

Development seeds 42-44:  python main_adaptive_sub_T2.py
Held-out seeds 45-54:     python main_adaptive_sub_T2.py --heldout
Results: results/v2_sub_dev/T2/ and results/v2_sub_heldout/T2/
"""

import argparse

from data.generation import generate_moment_matched_stream
from experiments.runner import labels_for_segments

# Stream and window settings (keep equal to main_T2.py for a paired comparison).
N = 300
M = 100
K_CONF = 6
SEGMENT_LENGTH = 700
SEEDS = (42, 43, 44)
HELDOUT_SEEDS = tuple(range(45, 55))
RANDOMIZE_FAMILIES = True  # Assign Gaussian/Laplace/Exponential/Uniform to IDs per seed.
MEANS = (0.0, 0.0, 0.0, 0.0)
STDS = (1.0, 2.0, 0.5, 3.0)
REG_LAMBDA = 0.1
MAX_DELAY = N + K_CONF
L = N              # B + L = 2n = 600 fits in a 700-sample episode
T_STAR = N         # time-uniform schedule offset


def make_stream(seed):
    """(data, change points, per-sample labels, metadata) for one seed."""
    data, cps, sequence, meta = generate_moment_matched_stream(
        'T2', SEGMENT_LENGTH, seed, MEANS, STDS, randomize_families=RANDOMIZE_FAMILIES,
        return_metadata=True)
    return data, cps, labels_for_segments(sequence, SEGMENT_LENGTH), meta


if __name__ == '__main__':
    from experiments.run_v2_sub import run_experiment
    parser = argparse.ArgumentParser()
    parser.add_argument('--heldout', action='store_true', help='seeds 45-54 instead of 42-44')
    run_experiment('T2', heldout=parser.parse_args().heldout)
