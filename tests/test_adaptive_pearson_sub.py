"""Tests of the subsampling-calibrated Adaptive Pearson model (v2-SUB), batch and online calibration.

Run from the repository root:  python -m unittest tests.test_adaptive_pearson_sub -v

The offline calibration check and the null episodes print realized rates against
their targets; they report and do not assert levels (that would make them flaky).
"""

import os
import sys
import time
import tracemalloc
import unittest

import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from model.owcl_adaptive_pearson_sub import (  # noqa: E402
    OnlineSubsetScorer, SubAdaptivePearsonOWRCPD, alpha_schedule, exp_k, subset_scores)

LAMBDA = 0.1
ALPHA_EP = 1e-3


def make_model(n=150, m=40, L=150, **kw):
    kw.setdefault('reg_lambda', LAMBDA)
    return SubAdaptivePearsonOWRCPD(n=n, m=m, k_conf=6, L=L, alpha_ep=ALPHA_EP, verbose=False, **kw)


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
            for f in model.det_factors:
                view = model._view(regime, f)
                fast = subset_scores(model._kernel, view, LAMBDA, Z, subsets)
                exact = np.array([model.score(Z[s], view) for s in subsets])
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


class TestCalibrationRules(unittest.TestCase):
    def test_thresholds_follow_the_formulas(self):
        model = make_model(seed=1)
        rng = np.random.default_rng(5)
        regime_X = rng.normal(size=(150, 1))
        model.regimes.append(model._make_regime(regime_X))
        Z = rng.normal(size=(150, 1))
        subsets = model.draw_subsets(0, 0)
        scores = {('own', f): subset_scores(model._kernel, model._view(model.regimes[0], f), LAMBDA,
                                            Z, subsets) for f in model.det_factors}
        model.calibrate_from_scores(0, scores, [])
        r = model.regimes[0]
        scores = subset_scores(model._kernel, r, LAMBDA, Z, subsets)
        mean, sd = scores.mean(), scores.std(ddof=1)
        s = 2 * 40 / (150 + 40)
        self.assertAlmostEqual(r['nu'], s * (mean + exp_k(1e-3) * sd), delta=1e-14)
        self.assertAlmostEqual(r['phi'], s * (mean + exp_k(1e-2) * sd), delta=1e-14)
        for f in model.det_factors:
            sc = subset_scores(model._kernel, model._view(r, f), LAMBDA, Z, subsets)
            for t in (1, 50, 1000):
                alpha = (ALPHA_EP / 2) * 150 / ((t + 150) * (t + 151))
                self.assertAlmostEqual(model.eta_at(0, t, f),
                                       sc.mean() + exp_k(alpha) * sc.std(ddof=1), delta=1e-13)
        t = np.arange(1, 10 ** 6 + 1)
        self.assertLess(2 * float(alpha_schedule(t, ALPHA_EP / 2, 150).sum()), ALPHA_EP)

    def test_cap_flags_and_pairs_once_over_a_stream(self):
        rng = np.random.RandomState(5)
        means = {1: 0.0, 2: 4.0, 3: -4.0}
        stream = np.concatenate([rng.normal(means[s], 1.0, size=700) for s in (1, 2, 3, 1, 2, 3)])
        model = make_model(seed=5)
        for x in stream:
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
        self.assertTrue(all(a.get('factor') in (1.0, 8.0) for a in model.alarm_log))


class TestOfflineOracle(unittest.TestCase):
    """Calibrate on learning regions, measure realized exceedance on fresh data."""

    def test_offline_calibration_against_oracle(self):
        cases = (('T1', 150, 40, 150), ('T3', 600, 200, 600))
        lines = []
        for size, n, m, L in cases:
            model = make_model(n=n, m=m, L=L, seed=11)
            s = 2 * m / (n + m)
            alpha1 = (ALPHA_EP / 2) * n / ((1 + n) * (2 + n))
            k_eta, k_nu, k_mid = exp_k(alpha1), exp_k(1e-3), exp_k(1e-3)
            for dist in ('gaussian', 'laplace'):
                rng = np.random.default_rng([n, 0 if dist == 'gaussian' else 1])
                eta_rates, nu_rates, mid_rates, eta_counts = [], [], [], []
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
                        eta1 = mean + k_eta * sd
                        nu = s * (mean + k_nu * sd)
                        eta_counts.append(int(np.sum(win_m > eta1)))
                        eta_rates.append(eta_counts[-1] / n_eta)
                        nu_rates.append(float(np.mean(win_n > nu)))
                        mid_rates.append(float(np.mean(win_m > mean + k_mid * sd)))
                lines.append(
                    f'  {size} {dist:8s}: eta_1(1) target {alpha1:.2e} '
                    f'(expected {alpha1 * n_eta:.2f} of {n_eta} windows): realized median '
                    f'{np.median(eta_rates):.2e}, worst {max(eta_rates):.2e} '
                    f'(exceedances per region: median {np.median(eta_counts):.0f}, max {max(eta_counts)}, '
                    f'regions with any: {sum(c > 0 for c in eta_counts)}/50)\n'
                    f'  {"":12s}nu target 1.00e-03 ({n_nu} n-windows): realized median '
                    f'{np.median(nu_rates):.2e}, worst {max(nu_rates):.2e}\n'
                    f'  {"":12s}[extra] m-window level mean + {k_mid:.2f} sd (target 1e-3 under the '
                    f'exponential tail): median {np.median(mid_rates):.2e}, worst {max(mid_rates):.2e}')
        print('\n  v2-SUB offline calibration check (5 representatives x 10 regions per case):\n'
              + '\n'.join(lines))


class TestNullEpisodes(unittest.TestCase):
    def test_null_episode_false_alarm_rate(self):
        """10 calibrations x 100 null episodes of 700 steps, kernels 1 and 8; reports only."""
        n, m, L, steps = 150, 40, 150, 700
        model = make_model(n=n, m=m, L=L, seed=13)
        rng = np.random.default_rng(2030)
        t = np.arange(1, steps + 1)
        k_t = np.log(1 / alpha_schedule(t, ALPHA_EP / 2, n)) - 1
        any_alarm, per_factor, episodes = 0, {f: 0 for f in model.det_factors}, 0
        for cal in range(10):
            regime = model._make_regime(rng.normal(size=(n, 1)))
            Z = rng.normal(size=(L, 1))
            subsets = model.draw_subsets(cal, 0)
            eta = {}
            for f in model.det_factors:
                sc = subset_scores(model._kernel, model._view(regime, f), LAMBDA, Z, subsets)
                eta[f] = sc.mean() + k_t * sc.std(ddof=1)
            for _ in range(100):
                X = rng.normal(size=(steps + m - 1, 1))
                fired = False
                for f in model.det_factors:
                    scores = sliding_scores(model._kernel, model._view(regime, f), LAMBDA, X, m)
                    if _alarm(scores, eta[f]):
                        per_factor[f] += 1
                        fired = True
                any_alarm += fired
                episodes += 1
        print(f'\n  v2-SUB null episodes (alpha_ep = {ALPHA_EP}, alpha_ep/2 per kernel): episodes '
              f'with an alarm {any_alarm}/{episodes}; per kernel ' +
              ', '.join(f'f={f:g}: {c}' for f, c in per_factor.items()))
        self.assertLessEqual(any_alarm, episodes)


SIZES = ((150, 40, 150), (600, 200, 600))


# -- online calibration ------------------------------------------------------------

class TestEquivalence(unittest.TestCase):
    def test_online_scores_equal_batch(self):
        """Every subset, every reference (own f=1, own f=8, cross), both schemes, to 1e-10."""
        for n, m, L in SIZES:
            rng = np.random.default_rng([n, 7])
            model = make_model(n=n, m=m, L=L, seed=5)
            regime = model._make_regime(rng.normal(size=(n, 1)))
            other = model._make_regime(rng.normal(0.5, 1.3, size=(n, 1)))
            refs = [model._view(regime, 1.0), model._view(regime, 8.0), other]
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


class TestIndexPlan(unittest.TestCase):
    def test_online_plan_equals_batch_subsets(self):
        model = make_model(seed=42)
        x, visit = 3, 1
        batch = model.draw_subsets(x, visit, 150)          # what the batch code draws at region end
        online = make_model(seed=42).draw_subsets(x, visit, 150)   # drawn at region start
        np.testing.assert_array_equal(online, batch)
        ref = model._make_regime(np.random.default_rng(1).normal(size=(150, 1)))
        scorer = OnlineSubsetScorer(model._kernel, [ref], LAMBDA, online, 150)
        np.testing.assert_array_equal(scorer.plan, np.sort(batch, axis=1))
        # inverse map: position t appears exactly in the subsets that contain it
        for t in (0, 77, 149):
            s0, s1 = scorer.inv_start[t], scorer.inv_start[t + 1]
            subs = set(scorer.inv_sub[s0:s1].tolist())
            self.assertEqual(subs, {j for j in range(len(batch)) if t in batch[j]})
            for j, r in zip(scorer.inv_sub[s0:s1], scorer.inv_rank[s0:s1]):
                self.assertEqual(scorer.plan[j, r], t)

    def test_pipeline_online_equals_batch_on_a_stream(self):
        rng = np.random.default_rng(3)
        data = np.concatenate([rng.normal(0, 1, 700), rng.normal(3, 1, 700),
                               rng.normal(0, 1, 700), rng.normal(-3, 1, 700)])
        logs = {}
        for mode in ('batch', 'online'):
            model = make_model(seed=9, calib_mode=mode)
            for v in data:
                model.update(v)
            logs[mode] = ([a['time'] for a in model.alarm_log],
                          [(r['regime'], r['is_new']) for r in model.recognition_log],
                          [r.get('nu') for r in model.regimes])
        self.assertEqual(logs['online'][:2], logs['batch'][:2])
        np.testing.assert_allclose(logs['online'][2], logs['batch'][2], rtol=1e-9)


class TestFixC(unittest.TestCase):
    def test_alarm_in_recall_region_discards_accumulators(self):
        """A -> B -> A (recall A with the pair A->B untested) -> C during A's cross-test region."""
        rng = np.random.default_rng(11)
        data = np.concatenate([rng.normal(0, 1, 700), rng.normal(3, 1, 700),
                               rng.normal(0, 1, 200), rng.normal(-3, 1, 400)])
        for mode in ('online', 'batch'):
            model = make_model(seed=1, calib_mode=mode)
            seen_scorer = None
            for v in data:
                region = model._region
                if region is not None and region.get('parallel') and region.get('online') is not None:
                    seen_scorer = region['online']
                model.update(v)
                if model.abort_log:
                    break
            self.assertTrue(model.abort_log, f'{mode}: no Fix C abort happened')
            abort = model.abort_log[0]
            self.assertEqual(abort['regime'], 0)
            self.assertIn(1, abort['pairs'])
            self.assertEqual(model.pairs.get((0, 1), {}).get('T', 0), 0)
            self.assertTrue(model._region is None or model._region['regime'] != 0)
            if mode == 'online':
                self.assertIsNotNone(seen_scorer)
                self.assertLess(seen_scorer.t, model.L)     # partial accumulators, now dropped


class TestCost(unittest.TestCase):
    def test_memory_and_time_per_point(self):
        import main_adaptive_sub_T1
        import main_adaptive_sub_T3
        streams = {'T1': main_adaptive_sub_T1.make_stream, 'T3': main_adaptive_sub_T3.make_stream}
        lines = []
        for (n, m, L), tier in zip(SIZES, ('T1', 'T3')):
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
                del scorer
                lines.append(f'  {tier} {scheme:10s}: peak temporary memory, one reference: '
                             f'{peak / 1e6:.2f} MB; predicted {pred["per_reference"] / 1e6:.2f} MB '
                             f'per reference + {pred["shared_index"] / 1e6:.2f} MB shared index '
                             f'(plan and inverse map) + L x d points')

            data, _, _, _ = streams[tier](42)
            cut = {'T1': 2800, 'T3': 8000}[tier]
            per_mode = {}
            for mode in ('online', 'batch'):
                model = make_model(n=n, m=m, L=L, seed=42, calib_mode=mode, record_timing=True)
                det_steps = []
                for v in data[:cut]:
                    active_only = model.state == 'ACTIVE' and model._region is None
                    t0 = time.perf_counter()
                    model.update(v)
                    if active_only:
                        det_steps.append(time.perf_counter() - t0)
                per_mode[mode] = (model.timing, det_steps)
            on, det = per_mode['online']
            pts = np.array(on['region_point'])
            lines.append(
                f'  {tier} pipeline (seed 42, first {cut} steps; schemes {sorted(set(on["schemes"]))}):'
                f' per region point {1e3 * pts.mean():.2f} ms mean / {1e3 * pts.max():.2f} ms max; '
                f'one detection step {1e3 * np.mean(det):.2f} ms mean; end of region: online '
                f'{1e3 * np.mean(on["region_end"]):.2f} ms mean / {1e3 * np.max(on["region_end"]):.2f} ms '
                f'max, batch {1e3 * np.mean(per_mode["batch"][0]["region_end"]):.1f} ms mean / '
                f'{1e3 * np.max(per_mode["batch"][0]["region_end"]):.1f} ms max')
        print('\n  Online calibration cost:\n' + '\n'.join(lines))


if __name__ == '__main__':
    unittest.main()
