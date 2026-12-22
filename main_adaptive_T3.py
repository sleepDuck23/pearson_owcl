"""Adaptive Pearson on ICASSP section 5.2, T3: 4 regimes with equal mean and variance.

The stream constants come from main_T3.py, so Pearson / MMD and the adaptive model see the
same observations for each seed. The model's fixed levels are in experiments/run_adaptive.py.

Development seeds:  python main_adaptive_T3.py
Held-out seeds:     python main_adaptive_T3.py --heldout
Results:            results/adaptive/runs/<dev|heldout>/T3/
"""

import argparse

from data.generation import generate_moment_matched_stream
from experiments.runner import labels_for_segments
from main_T3 import (  # noqa: F401  (stream constants shared with the Pearson / MMD main)
    K_CONF, M, MAX_DELAY, MEANS, N, RANDOMIZE_FAMILIES, REG_LAMBDA, SEEDS, SEGMENT_LENGTH, STDS,
)

HELDOUT_SEEDS = tuple(range(55, 65))
L = N              # B + L = 2n fits in an episode
T_STAR = N         # time-uniform schedule offset


def make_stream(seed):
    """(data, change points, per-sample labels, metadata) for one seed."""
    data, cps, sequence, meta = generate_moment_matched_stream(
        'T3', SEGMENT_LENGTH, seed, MEANS, STDS, randomize_families=RANDOMIZE_FAMILIES,
        return_metadata=True)
    return data, cps, labels_for_segments(sequence, SEGMENT_LENGTH), meta


if __name__ == '__main__':
    from experiments.run_adaptive import run_experiment
    parser = argparse.ArgumentParser()
    parser.add_argument('--heldout', action='store_true', help='held-out seeds instead of SEEDS')
    run_experiment('T3', heldout=parser.parse_args().heldout)
