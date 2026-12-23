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
    AdaptiveOWRCPD, OnlineSubsetScorer, alpha_schedule, exp_k, schur_append, subset_scores)
from model.owcl_pearson import median_gamma, squared_distances  # noqa: E402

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


# ---------------------------------------------------------------------------
# G by Schur updates (quick: small random arrays)
# ---------------------------------------------------------------------------

def direct_regime(X, factor, reg_lambda=LAMBDA):
    """The same regime computed directly: full distance matrix and a direct inverse.
    The direct inverse is used only here, as the reference."""
    X = np.asarray(X, dtype=float).reshape(len(X), -1)
    D = squared_distances(X, X)
    np.fill_diagonal(D, 0.0)
    gamma = median_gamma(D, factor, 0.1)
    K = np.exp(-gamma * D)
    n = len(X)
    W = np.linalg.solve(K + n * reg_lambda * np.eye(n), np.eye(n))
    return dict(X=X, W=(W + W.T) / 2, mu_K=K.mean(axis=1), gamma=gamma, K=K)


def rel_err(a, b):
    return float(np.linalg.norm(np.asarray(a) - np.asarray(b)) / np.linalg.norm(b))


class TestSchurGram(unittest.TestCase):
    TOL = 1e-10

    def test_schur_build_equals_direct_inverse(self):
        rng = np.random.default_rng(0)
        model = make_model(n=60, m=20, L=60)
        for d, scale in ((1, 1.0), (3, 0.3), (8, 2.0)):
            X = rng.normal(scale=scale, size=(60, d))
            ref = direct_regime(X, model.bandwidth_factor)
            regime = model._make_regime(X)
            self.assertNotIn('_schur', regime)
            self.assertAlmostEqual(regime['gamma'], ref['gamma'], delta=1e-12 * ref['gamma'])
            self.assertLess(rel_err(regime['mu_K'], ref['mu_K']), self.TOL)
            self.assertLess(rel_err(regime['W'], ref['W']), self.TOL)

    def test_delta_at_least_n_lambda_at_every_update(self):
        rng = np.random.default_rng(1)
        n = 50
        n_lambda = n * LAMBDA
        for d in (1, 4):
            ref = direct_regime(rng.normal(size=(n, d)), 2.0)
            G = np.zeros((n, n))
            deltas = [schur_append(G, r, ref['K'], n_lambda) for r in range(n)]
            self.assertGreaterEqual(min(deltas), n_lambda)
            self.assertLess(rel_err(G, ref['W']), self.TOL)
            # Partial G after r updates is the inverse of the leading r x r block.
            G = np.zeros((n, n))
            for r in range(20):
                schur_append(G, r, ref['K'], n_lambda)
            lead = np.linalg.inv(ref['K'][:20, :20] + n_lambda * np.eye(20))
            self.assertLess(rel_err(G[:20, :20], lead), self.TOL)
        model = make_model(n=60, m=20, L=60)
        regime = model._make_regime(rng.normal(size=(60, 2)))
        self.assertGreaterEqual(regime['schur_min_delta'], 60 * LAMBDA)

    def test_stream_schedule_and_calibration_equal_direct(self):
        """First regime of a stream: distances accumulated while B arrives, G complete within
        the first h = floor(L/2) region arrivals, own scores waiting until arrival h + 1 and then
        two per arrival, and the subset scores, mean and std equal to the direct computation."""
        n, m, S = 30, 10, 60
        for L, scheme in ((41, 'per-point'), (40, 'per-subset'), (41, 'per-subset')):
            model = make_model(n=n, m=m, L=L, n_subsets=S, online_scheme=scheme, seed=3)
            captured = {}
            original = model.calibrate_from_scores

            def capture(x, scores, cross, own=True, _orig=original):
                captured.update(scores)
                return _orig(x, scores, cross, own)

            model.calibrate_from_scores = capture
            X = np.random.default_rng(L).normal(size=(n + L, 2))
            h = L // 2
            per_step = -(-n // h)
            complete_at = -(-n // per_step)                 # region arrival, <= h
            for t, x in enumerate(X, start=1):
                model.update(x)
                c = t - n                                   # region arrival
                if c >= 0:
                    self.assertEqual(model.regimes[0]['W'] is None, c < complete_at)
                if 0 < c <= h:
                    self.assertEqual(model._region['online'].pending(0), c)
                if h < c < L:
                    self.assertEqual(model._region['online'].pending(0), max(0, 2 * h - c))
            self.assertIsNone(model._region)
            ref = direct_regime(X[:n], model.bandwidth_factor)
            regime = model.regimes[0]
            self.assertLess(rel_err(regime['W'], ref['W']), self.TOL)
            self.assertGreaterEqual(regime['schur_min_delta'], n * LAMBDA)
            direct = subset_scores(model._kernel, ref, LAMBDA, X[n:], model.draw_subsets(0, 0, L))
            online = captured[('own', 0)]
            self.assertLess(rel_err(online, direct), self.TOL)
            self.assertAlmostEqual(regime['score_mean'], float(np.mean(direct)),
                                   delta=self.TOL * abs(np.mean(direct)))
            self.assertAlmostEqual(regime['score_sd'], float(np.std(direct, ddof=1)),
                                   delta=self.TOL * np.std(direct, ddof=1))

    def test_deferred_and_live_references_equal_direct(self):
        """A new regime's G built while its region streams (own scores deferred, then two per
        arrival) next to an older, complete regime scored from arrival 1."""
        rng = np.random.default_rng(7)
        n, m, L, S = 30, 10, 36, 50
        model = make_model(n=n, m=m, L=L, n_subsets=S)
        old = model._make_regime(rng.normal(1.0, 1.5, size=(n, 2)))
        new = model._make_regime(rng.normal(size=(n, 2)), build=False)
        Z = rng.normal(size=(L, 2))
        subsets = model.draw_subsets(1, 0, L)
        for scheme in ('per-point', 'per-subset'):
            new_run = model._make_regime(new['X'], build=False)
            scorer = OnlineSubsetScorer(model._kernel, [new_run, old], LAMBDA, subsets, L, scheme,
                                        deferred=(0,))
            h = L // 2
            for c, z in enumerate(Z, start=1):
                scorer.push(z)
                self.assertEqual(scorer.refs[1]['done'], c)          # older regime: live
                if c <= h:
                    model._schur_steps(new_run, -(-n // h))
                else:
                    scorer.advance(0, 2)
            self.assertEqual(scorer.pending(0), 0)
            own, cross = scorer.scores()
            ref_new = direct_regime(new['X'], model.bandwidth_factor)
            ref_old = direct_regime(old['X'], model.bandwidth_factor)
            self.assertLess(rel_err(own, subset_scores(model._kernel, ref_new, LAMBDA, Z, subsets)),
                            self.TOL)
            self.assertLess(rel_err(cross, subset_scores(model._kernel, ref_old, LAMBDA, Z, subsets)),
                            self.TOL)
            with self.assertRaises(RuntimeError):
                part = OnlineSubsetScorer(model._kernel, [new_run], LAMBDA, subsets, L, scheme,
                                          deferred=(0,))
                for z in Z:
                    part.push(z)
                part.scores()                                        # points still pending


if __name__ == '__main__':
    unittest.main()
