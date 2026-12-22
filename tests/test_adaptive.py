"""Tests of the adaptive model (model/owcl_adaptive.py).

Run from the repository root:  python -m unittest tests.test_adaptive -v

The offline calibration check and the null simulation print realized rates against their
targets; they report and do not assert levels (that would make them flaky).
"""

import os
import sys
import tracemalloc
import unittest

import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from model.owcl_adaptive import (  # noqa: E402
    AdaptiveOWRCPD, OnlineSubsetScorer, alpha_schedule, exp_k, subset_scores)

LAMBDA = 0.1
ALPHA_EP = 1e-3
SIZES = ((150, 40, 150), (600, 200, 600))


def make_model(n=150, m=40, L=150, factor=2.0, **kw):
    return AdaptiveOWRCPD(n=n, m=m, k_conf=6, L=L, bandwidth_factor=factor, alpha_ep=ALPHA_EP,
                          reg_lambda=LAMBDA, verbose=False, **kw)


def sliding_scores(kernel, reference, reg_lambda, X, w, count=None, chunk=4000):
    """Scores of the sliding w-windows X[s:s+w] (s = 0..count-1) against a reference,
    same formula as pearson_score; O(N (n + w)) kernel evaluations."""
    X = np.asarray(X, dtype=float).reshape(len(X), -1)
    N = len(X)
    count = N - w + 1 if count is None else count
    R = np.asarray(reference['X'], dtype=float).reshape(len(reference['X']), -1)
    gamma, W = reference['gamma'], reference['W']
    mu_K = np.asarray(reference['mu_K'], dtype=float)
    mean_K_R = float(np.mean(mu_K))
    # Sum of K over each window: diagonal (k(x, x) = 1) plus twice the band d = 1..w-1.
    S = np.full(count, float(w))
    starts = np.arange(count)
    for d in range(1, w):
        band = np.exp(-gamma * np.sum((X[:N - d] - X[d:]) ** 2, axis=1))
        P = np.concatenate([[0.0], np.cumsum(band)])
        S += 2 * (P[starts + w - d] - P[starts])
    out = np.empty(count)
    for a in range(0, count, chunk):
        b = min(count, a + chunk)
        K = kernel(R, X[a:b + w - 1], gamma)                    # n x (c + w - 1)
        C = np.concatenate([np.zeros((len(R), 1)), np.cumsum(K, axis=1)], axis=1)
        H = (C[:, w:w + b - a] - C[:, :b - a]) / w              # n x c
        A = H - mu_K[:, None]
        quad = np.einsum('ic,ic->c', A, W @ A)
        mmd2 = mean_K_R + S[a:b] / (w * w) - 2 * H.mean(axis=0)
        out[a:b] = 0.5 * np.maximum(0.0, (mmd2 - quad) / reg_lambda)
    return out


def draw(dist, rng, size):
    if dist == 'gaussian':
        return rng.normal(size=(size, 1))
    return rng.laplace(scale=1 / np.sqrt(2), size=(size, 1))     # unit variance


def three_regime_stream(seed=5):
    rng = np.random.RandomState(seed)
    means = {1: 0.0, 2: 4.0, 3: -4.0}
    return np.concatenate([rng.normal(means[s], 1.0, size=700) for s in (1, 2, 3, 1, 2, 3)])


def _alarm(scores, eta, k_conf=6):
    run = 0
    for v, h in zip(scores, eta):
        run = run + 1 if v > h else 0
        if run >= k_conf:
            return True
    return False


class TestScoring(unittest.TestCase):
    def test_subset_scores_equal_pipeline_score(self):
        rng = np.random.default_rng(3)
        model = make_model()
        for d in (1, 3):
            regime = model._make_regime(rng.normal(size=(150, d)))
            Z = rng.laplace(size=(150, d))
            subsets = model.draw_subsets(0, 0)[:25]
            fast = subset_scores(model._kernel, regime, LAMBDA, Z, subsets)
            exact = np.array([model.score(Z[s], regime) for s in subsets])
            np.testing.assert_allclose(fast, exact, rtol=1e-11, atol=1e-14)

    def test_sliding_helper_equals_pipeline_score(self):
        rng = np.random.default_rng(4)
        model = make_model()
        regime = model._make_regime(rng.normal(size=(150, 1)))
        X = rng.normal(size=(300, 1))
        fast = sliding_scores(model._kernel, regime, LAMBDA, X, 40, chunk=50)
        exact = np.array([model.score(X[s:s + 40], regime) for s in range(len(fast))])
        np.testing.assert_allclose(fast, exact, rtol=1e-10, atol=1e-13)

    def test_subsets_reproducible_and_without_replacement(self):
        a, b = make_model(seed=7), make_model(seed=7)
        s1, s2 = a.draw_subsets(2, 0), b.draw_subsets(2, 0)
        np.testing.assert_array_equal(s1, s2)
        self.assertEqual(s1.shape, (500, 40))
        self.assertTrue(all(len(set(row)) == 40 for row in s1))
        self.assertFalse(np.array_equal(s1, a.draw_subsets(2, 1)))   # another visit
        self.assertFalse(np.array_equal(s1, make_model(seed=8).draw_subsets(2, 0)))


class TestSingleKernel(unittest.TestCase):
    def test_only_one_kernel_per_regime(self):
        """Every kernel evaluation (detection, calibration, recognition, cap) uses a regime's gamma."""
        for factor in (1.0, 2.0):
            model = make_model(factor=factor, seed=5)
            used, original = set(), model._rbf_kernel

            def recording(X, Y, gamma_override=None, _orig=original, _used=used):
                _used.add(model.gamma if gamma_override is None else gamma_override)
                return _orig(X, Y, gamma_override)

            model._rbf_kernel = recording
            for x in three_regime_stream():
                model.update(x)
            self.assertGreaterEqual(len(model.regimes), 2)
            self.assertTrue(model.pairs)                              # the cap ran
            self.assertEqual(used, {r['gamma'] for r in model.regimes})

    def test_bandwidth_rule(self):
        rng = np.random.default_rng(1)
        X = rng.normal(size=(150, 2))
        d = ((X[:, None, :] - X[None, :, :]) ** 2).sum(-1)
        s = np.median(d[np.triu_indices(150, 1)])
        for factor in (1.0, 2.0):
            self.assertAlmostEqual(make_model(factor=factor)._make_regime(X)['gamma'],
                                   factor / (2 * s), delta=1e-12)


class TestCalibrationRules(unittest.TestCase):
    def test_thresholds_follow_the_formulas(self):
        model = make_model(seed=1)
        rng = np.random.default_rng(5)
        model.regimes.append(model._make_regime(rng.normal(size=(150, 1))))
        Z = rng.normal(size=(150, 1))
        subsets = model.draw_subsets(0, 0)
        scores = subset_scores(model._kernel, model.regimes[0], LAMBDA, Z, subsets)
        model.calibrate_from_scores(0, {('own', 0): scores}, [])
        r = model.regimes[0]
        mean, sd = scores.mean(), scores.std(ddof=1)
        s = 2 * 40 / (150 + 40)
        self.assertAlmostEqual(r['nu'], s * (mean + exp_k(1e-3) * sd), delta=1e-14)
        self.assertAlmostEqual(r['phi'], s * (mean + exp_k(1e-2) * sd), delta=1e-14)
        for t in (1, 50, 1000):
            alpha = ALPHA_EP * 150 / ((t + 150) * (t + 151))           # the full alpha_ep
            self.assertAlmostEqual(model.eta_at(0, t), mean + exp_k(alpha) * sd, delta=1e-13)
        self.assertEqual(r['eta'], model.eta_at(0, 1))                 # used by the det flags
        t = np.arange(1, 10 ** 6 + 1)
        self.assertLess(float(alpha_schedule(t, ALPHA_EP, 150).sum()), ALPHA_EP)

    def test_cap_flags_and_pairs_once_over_a_stream(self):
        model = make_model(seed=5)
        for x in three_regime_stream():
            model.update(x)
        self.assertGreaterEqual(len(model.regimes), 2)
        evaluated = [(a['source'], a['regime']) for a in model.nu_adjustments]
        self.assertEqual(len(evaluated), len(set(evaluated)))
        self.assertEqual(set(evaluated), set(model.pairs))
        for a in model.nu_adjustments:
            phi = model.regimes[a['regime']]['phi']
            self.assertLessEqual(a['new'], a['old'] + 1e-15)
            self.assertGreaterEqual(a['new'], phi - 1e-15)
        for flags in model.pairs.values():
            self.assertEqual(flags['T'], 1)
        self.assertEqual(len(model.pearson_div_scores), model.t)


class TestOfflineOracle(unittest.TestCase):
    """Calibrate on learning regions, measure realized exceedance on fresh data."""

    def test_offline_calibration_against_oracle(self):
        cases = (('T1', 150, 40, 150), ('T3', 600, 200, 600))
        lines = []
        for size, n, m, L in cases:
            model = make_model(n=n, m=m, L=L, seed=11)
            s = 2 * m / (n + m)
            alpha1 = ALPHA_EP * n / ((1 + n) * (2 + n))
            k_eta, k_nu = exp_k(alpha1), exp_k(1e-3)
            for dist in ('gaussian', 'laplace'):
                rng = np.random.default_rng([n, 0 if dist == 'gaussian' else 1])
                eta_rates, nu_rates, eta_counts = [], [], []
                n_eta, n_nu = 50000, 20000
                for rep in range(5):
                    regime = model._make_regime(draw(dist, rng, n))
                    fresh = draw(dist, rng, n_eta + n - 1)
                    win_m = sliding_scores(model._kernel, regime, LAMBDA, fresh, m, count=n_eta)
                    win_n = sliding_scores(model._kernel, regime, LAMBDA, fresh, n, count=n_nu)
                    for region in range(10):
                        Z = draw(dist, rng, L)
                        sc = subset_scores(model._kernel, regime, LAMBDA, Z,
                                           model.draw_subsets(rep, region, L))
                        mean, sd = sc.mean(), sc.std(ddof=1)
                        eta_counts.append(int(np.sum(win_m > mean + k_eta * sd)))
                        eta_rates.append(eta_counts[-1] / n_eta)
                        nu_rates.append(float(np.mean(win_n > s * (mean + k_nu * sd))))
                lines.append(
                    f'  {size} {dist:8s}: eta(1) target {alpha1:.2e}: realized median '
                    f'{np.median(eta_rates):.2e}, worst {max(eta_rates):.2e} '
                    f'(regions with any exceedance: {sum(c > 0 for c in eta_counts)}/50); '
                    f'nu target 1.00e-03: realized median {np.median(nu_rates):.2e}, '
                    f'worst {max(nu_rates):.2e}')
        print('\n  Offline calibration check (5 representatives x 10 regions per case):\n'
              + '\n'.join(lines))


class TestNullEpisodes(unittest.TestCase):
    def test_null_simulation(self):
        """10 calibrations x 100 change-free episodes of 700 steps (T1 sizes); reports only."""
        n, m, L, steps = 150, 40, 150, 700
        t = np.arange(1, steps + 1)
        k_t = np.log(1 / alpha_schedule(t, ALPHA_EP, n)) - 1
        lines = []
        for factor in (1.0, 2.0):
            model = make_model(n=n, m=m, L=L, factor=factor, seed=13)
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
        print(f'\n  Null simulation (alpha_ep = {ALPHA_EP}):\n' + '\n'.join(lines))


class TestOnlineScorer(unittest.TestCase):
    def test_online_scores_equal_batch(self):
        """Every subset, own and cross references, both schemes, to 1e-10."""
        for n, m, L in SIZES:
            rng = np.random.default_rng([n, 7])
            model = make_model(n=n, m=m, L=L, seed=5)
            refs = [model._make_regime(rng.normal(size=(n, 1))),
                    model._make_regime(rng.normal(0.5, 1.3, size=(n, 1)))]
            for trial in range(2):
                Z = rng.normal(size=(L, 1))
                subsets = model.draw_subsets(trial, 0, L)
                batch = [subset_scores(model._kernel, r, LAMBDA, Z, subsets) for r in refs]
                for scheme in ('per-point', 'per-subset'):
                    scorer = OnlineSubsetScorer(model._kernel, refs, LAMBDA, subsets, L, scheme)
                    for z in Z:
                        scorer.push(z)
                    for on, b in zip(scorer.scores(), batch):
                        np.testing.assert_allclose(on, b, rtol=1e-10, atol=0,
                                                   err_msg=f'n={n} scheme={scheme}')

    def test_scheme_choice_by_memory(self):
        for n, m, L, expected in ((150, 40, 150, 'per-point'), (600, 200, 600, 'per-subset')):
            model = make_model(n, m, L)
            ref = model._make_regime(np.random.default_rng(0).normal(size=(n, 1)))
            scorer = OnlineSubsetScorer(model._kernel, [ref], LAMBDA, model.draw_subsets(0, 0, L), L)
            self.assertEqual(scorer.scheme, expected)       # S = 500: per-point iff S >= L

    def test_plan_and_inverse_map(self):
        model = make_model(seed=42)
        subsets = model.draw_subsets(3, 1, 150)
        ref = model._make_regime(np.random.default_rng(1).normal(size=(150, 1)))
        scorer = OnlineSubsetScorer(model._kernel, [ref], LAMBDA, subsets, 150)
        np.testing.assert_array_equal(scorer.plan, np.sort(subsets, axis=1))
        # inverse map: position t appears exactly in the subsets that contain it
        for t in (0, 77, 149):
            s0, s1 = scorer.inv_start[t], scorer.inv_start[t + 1]
            self.assertEqual(set(scorer.inv_sub[s0:s1].tolist()),
                             {j for j in range(len(subsets)) if t in subsets[j]})
            for j, r in zip(scorer.inv_sub[s0:s1], scorer.inv_rank[s0:s1]):
                self.assertEqual(scorer.plan[j, r], t)

    def test_both_schemes_give_the_same_run(self):
        rng = np.random.default_rng(3)
        data = np.concatenate([rng.normal(0, 1, 700), rng.normal(3, 1, 700),
                               rng.normal(0, 1, 700), rng.normal(-3, 1, 700)])
        logs = {}
        for scheme in ('per-point', 'per-subset'):
            model = make_model(seed=9, online_scheme=scheme)
            for v in data:
                model.update(v)
            logs[scheme] = ([a['time'] for a in model.alarm_log],
                            [(r['regime'], r['is_new']) for r in model.recognition_log],
                            [r.get('nu') for r in model.regimes])
        self.assertEqual(logs['per-point'][:2], logs['per-subset'][:2])
        np.testing.assert_allclose(logs['per-point'][2], logs['per-subset'][2], rtol=1e-9)

    def test_memory_against_prediction(self):
        """Peak temporary memory of one region, one reference, against the prediction; reports only."""
        lines = []
        for n, m, L in SIZES:
            rng = np.random.default_rng([n, 9])
            model = make_model(n=n, m=m, L=L, seed=2)
            ref = model._make_regime(rng.normal(size=(n, 1)))
            Z = rng.normal(size=(L, 1))
            subsets = model.draw_subsets(0, 0, L)
            for scheme in ('per-point', 'per-subset'):
                tracemalloc.start()
                scorer = OnlineSubsetScorer(model._kernel, [ref], LAMBDA, subsets, L, scheme)
                for z in Z:
                    scorer.push(z)
                scorer.scores()
                _, peak = tracemalloc.get_traced_memory()
                tracemalloc.stop()
                pred = scorer.predicted_bytes()
                lines.append(f'  n={n} {scheme:10s}: peak {peak / 1e6:.2f} MB; predicted '
                             f'{pred["per_reference"] / 1e6:.2f} MB per reference + '
                             f'{pred["shared_index"] / 1e6:.2f} MB shared index + L x d points')
        print('\n  Online calibration memory:\n' + '\n'.join(lines))


class TestAbortedCrossTest(unittest.TestCase):
    def test_alarm_in_recall_region_discards_accumulators(self):
        """A -> B -> A (recall A with the pair A->B untested) -> C during A's cross-test region."""
        rng = np.random.default_rng(11)
        data = np.concatenate([rng.normal(0, 1, 700), rng.normal(3, 1, 700),
                               rng.normal(0, 1, 200), rng.normal(-3, 1, 400)])
        model = make_model(factor=1.0, seed=1)
        seen_scorer = None
        for v in data:
            region = model._region
            if region is not None and region.get('parallel'):
                seen_scorer = region['online']
            model.update(v)
            if model.abort_log:
                break
        self.assertTrue(model.abort_log, 'no aborted cross test happened')
        abort = model.abort_log[0]
        self.assertEqual(abort['regime'], 0)
        self.assertIn(1, abort['pairs'])
        self.assertEqual(model.pairs.get((0, 1), {}).get('T', 0), 0)
        self.assertTrue(model._region is None or model._region['regime'] != 0)
        self.assertIsNotNone(seen_scorer)
        self.assertLess(seen_scorer.t, model.L)     # partial accumulators, now dropped


if __name__ == '__main__':
    unittest.main()
