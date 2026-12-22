"""Checks of v2-SUB1 (one kernel per regime).

Run from the repository root:  python -m unittest tests.test_adaptive_pearson_sub1 -v

The null simulation prints the number of episodes with an alarm; it does not assert a level.
"""

import os
import sys
import unittest

import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from model.owcl_adaptive_pearson_sub import SubAdaptivePearsonOWRCPD, alpha_schedule, exp_k, subset_scores  # noqa: E402
from model.owcl_adaptive_pearson_sub1 import KernelCheckError, SubOneKernelAdaptivePearsonOWRCPD  # noqa: E402
from tests.test_adaptive_pearson_sub import _alarm, sliding_scores  # noqa: E402

LAMBDA = 0.1
ALPHA_EP = 1e-3


def make_sub1(factor=2.0, n=150, m=40, L=150, **kw):
    return SubOneKernelAdaptivePearsonOWRCPD(n=n, m=m, k_conf=6, L=L, bandwidth_factor=factor,
                                             alpha_ep=ALPHA_EP, reg_lambda=LAMBDA, verbose=False, **kw)


def three_regime_stream(seed=5):
    rng = np.random.RandomState(seed)
    means = {1: 0.0, 2: 4.0, 3: -4.0}
    return np.concatenate([rng.normal(means[s], 1.0, size=700) for s in (1, 2, 3, 1, 2, 3)])


class TestOneKernel(unittest.TestCase):
    def test_only_one_kernel_per_reference(self):
        for factor in (1.0, 2.0):
            model = make_sub1(factor, seed=5)
            for x in three_regime_stream():
                model.update(x)
            self.assertEqual(model.det_factors, (factor,))
            self.assertGreaterEqual(len(model.regimes), 2)
            for r in model.regimes:
                self.assertEqual(r['views'], {})                     # one G per regime
                self.assertEqual(set(r['sub_mean']), {factor})       # one calibration kernel
            # every kernel evaluated (detection, calibration, recognition, cap) was a regime's gamma
            self.assertEqual(model.kernel_gammas_used, {r['gamma'] for r in model.regimes})
            self.assertTrue(model.pairs)                              # the cap ran
            self.assertTrue(all(a['factor'] == factor for a in model.alarm_log))
            with self.assertRaises(KernelCheckError):
                model._kernel(np.zeros((2, 1)), np.zeros((2, 1)), 123.0)

    def test_bandwidth_rule(self):
        rng = np.random.default_rng(1)
        X = rng.normal(size=(150, 2))
        d = ((X[:, None, :] - X[None, :, :]) ** 2).sum(-1)
        s = np.median(d[np.triu_indices(150, 1)])
        for factor in (1.0, 2.0):
            self.assertAlmostEqual(make_sub1(factor)._make_regime(X)['gamma'], factor / (2 * s), delta=1e-12)

    def test_full_alpha_single_threshold(self):
        model = make_sub1(2.0, seed=3)
        data = three_regime_stream()[:300]
        for x in data:
            model.update(x)
        r = model.regimes[0]
        for t in (1, 10, 1000):
            alpha = ALPHA_EP * 150 / ((t + 150) * (t + 151))
            self.assertAlmostEqual(model.eta_at(0, t), r['sub_mean'][2.0] + exp_k(alpha) * r['sub_sd'][2.0],
                                   delta=1e-14)
        self.assertEqual(r['eta'], model.eta_at(0, 1))               # det flag threshold


class TestFactorOneMatchesSub(unittest.TestCase):
    def test_calibration_equals_v2_sub_factor_1_kernel(self):
        """Same stream and subsets: v2-SUB1(factor 1) calibration = v2-SUB's factor-1 kernel."""
        data = three_regime_stream()[:300]                           # first regime: B + region
        for mode in ('online', 'batch'):
            sub = SubAdaptivePearsonOWRCPD(n=150, m=40, k_conf=6, L=150, alpha_ep=ALPHA_EP,
                                           reg_lambda=LAMBDA, seed=7, calib_mode=mode, verbose=False)
            one = make_sub1(1.0, seed=7, calib_mode=mode)
            for x in data:
                sub.update(x)
                one.update(x)
            a, b = sub.regimes[0], one.regimes[0]
            self.assertEqual(a['gamma'], b['gamma'])
            self.assertEqual(b['sub_mean'][1.0], a['sub_mean'][1.0])
            self.assertEqual(b['sub_sd'][1.0], a['sub_sd'][1.0])
            self.assertEqual(b['nu'], a['nu'])
            self.assertEqual(b['phi'], a['phi'])
            np.testing.assert_array_equal(b['W'], a['W'])


class TestNullEpisodes(unittest.TestCase):
    def test_null_episodes_factors_1_and_2(self):
        """10 calibrations x 100 null episodes of 700 steps (T1 sizes), one kernel, full alpha_ep."""
        n, m, L, steps = 150, 40, 150, 700
        t = np.arange(1, steps + 1)
        k_t = np.log(1 / alpha_schedule(t, ALPHA_EP, n)) - 1
        lines = []
        for factor in (1.0, 2.0):
            model = make_sub1(factor, seed=13)
            rng = np.random.default_rng(2030)                         # same data for both factors
            alarms = episodes = 0
            for cal in range(10):
                regime = model._make_regime(rng.normal(size=(n, 1)))
                Z = rng.normal(size=(L, 1))
                sc = subset_scores(model._kernel, regime, LAMBDA, Z, model.draw_subsets(cal, 0))
                eta = sc.mean() + k_t * sc.std(ddof=1)
                for _ in range(100):
                    X = rng.normal(size=(steps + m - 1, 1))
                    alarms += _alarm(sliding_scores(model._kernel, regime, LAMBDA, X, m), eta)
                    episodes += 1
            lines.append(f'  factor {factor:g}: episodes with an alarm {alarms}/{episodes}')
        print('\n  v2-SUB1 null episodes (alpha_ep = 1e-3, one kernel):\n' + '\n'.join(lines))


if __name__ == '__main__':
    unittest.main()
