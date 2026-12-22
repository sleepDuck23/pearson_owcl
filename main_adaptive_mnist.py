"""Adaptive Pearson on ICASSP section 5.3: MNIST sequences A and B.

Uses main_mnist.py's data helpers and constants, so Pearson / MMD and the adaptive model see
the same PCA coordinates. The 300-sample episodes cannot fit B + L = 2n = 300 plus detection,
so L = n/2 = 75. The model's fixed levels are in experiments/run_adaptive.py.

Run:      python main_adaptive_mnist.py
Results:  results/adaptive/runs/dev/mnist/
"""

import os

# Multithreaded BLAS changes the PCA coordinates in the last digits (~1e-15), which changes
# the stream hash. One thread reproduces the recorded streams bit for bit. (Effective only
# when this file is run as a script or in a fresh process, before NumPy is imported.)
for _var in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ.setdefault(_var, '1')

import numpy as np  # noqa: E402
from sklearn.decomposition import PCA  # noqa: E402

from main_mnist import (  # noqa: E402,F401  (constants shared with the Pearson / MMD main)
    EVALUATION_SEED, K_CONF, M, MAX_DELAY, N, PCA_DIM, PCA_IMAGES_PER_DIGIT, REG_LAMBDA,
    SAMPLES_PER_DIGIT, SEQUENCES, SPLIT_SEED, build_mnist_stream, load_mnist_partitions,
)

L = N // 2         # 75: 300-sample episodes cannot fit B + L = 2n
T_STAR = N         # time-uniform schedule offset


def make_streams():
    """{name: (data, change points, digit sequence)}, built as main_mnist.py builds them."""
    preprocessing, evaluation_pools = load_mnist_partitions(PCA_IMAGES_PER_DIGIT, SPLIT_SEED)
    pca = PCA(n_components=PCA_DIM, random_state=SPLIT_SEED)
    pca.fit(preprocessing)
    rng = np.random.RandomState(EVALUATION_SEED)
    evaluation_pools = {digit: images[rng.permutation(len(images))]
                        for digit, images in evaluation_pools.items()}
    offsets, streams = {}, {}
    for name, sequence in SEQUENCES.items():
        raw, cps = build_mnist_stream(sequence, evaluation_pools, SAMPLES_PER_DIGIT, offsets)
        streams[name] = (pca.transform(raw), cps, sequence)
    return streams


if __name__ == '__main__':
    from experiments.run_adaptive import run_experiment
    run_experiment('mnist')
