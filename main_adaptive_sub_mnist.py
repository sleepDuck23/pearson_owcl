"""Adaptive Pearson with subsampling calibration (v2-SUB) on ICASSP section 5.3: MNIST A and B.

Reuses main_mnist.py's data helpers with the same constants, so the Pearson / MMD and the
adaptive pipelines see the same PCA coordinates (compare config.stream_sha256).
The 300-sample episodes cannot fit B + L = 2n = 300 plus detection, so L = n/2 = 75.
The model and its fixed levels are in experiments/run_v2_sub.py.

Run:  python main_adaptive_sub_mnist.py
Results: results/v2_sub_dev/mnist_A/ and results/v2_sub_dev/mnist_B/
"""

import os

# Multithreaded BLAS changes the PCA coordinates in the last digits (~1e-15), which changes
# the stream hash. One thread reproduces the recorded streams bit for bit. (Effective only
# when this file is run as a script or in a fresh process, before NumPy is imported.)
for _var in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ.setdefault(_var, '1')

import numpy as np  # noqa: E402
from sklearn.decomposition import PCA  # noqa: E402

from main_mnist import build_mnist_stream, load_mnist_partitions  # noqa: E402

N = 150
M = 40
K_CONF = 6
SAMPLES_PER_DIGIT = 300
PCA_DIM = 50
SEQUENCES = {
    'A': (3, 1, 4, 1, 5, 9, 2, 6, 5, 3, 5),
    'B': (4, 9, 4, 8, 3, 8, 9, 3, 4, 8, 3),
}
PCA_IMAGES_PER_DIGIT = 500
SPLIT_SEED = 2027
EVALUATION_SEED = 42
REG_LAMBDA = 0.1
MAX_DELAY = M + K_CONF
L = N // 2         # 75: 300-sample episodes cannot fit B + L = 2n
T_STAR = N         # time-uniform schedule offset


def make_streams():
    """Same construction as main_mnist.py."""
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
    from experiments.run_v2_sub import run_experiment
    run_experiment('mnist')
