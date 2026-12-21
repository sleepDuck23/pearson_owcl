"""Adaptive Pearson with subsampling calibration ("v2-SUB"), self-contained.

Open-world change detection with per-regime thresholds calibrated from each regime's own
data. It imports only the Pearson helpers of ``model.owcl_pearson`` (score, bandwidth,
Gram inverse); nothing else.

Per regime x the model stores a fixed representative R_x (n observations), its bandwidth
gamma_x (median heuristic, factor 1), G_x = (K_R + n lambda I)^-1, and one extra detection
kernel per extra factor (default: factor 8) on the same R_x. These are never replaced.

Detection (time-uniform schedule):
* Score the last m observations against R_cur with every detection kernel f.
* eta_x,f(t) = s_f + (log(1/alpha_t,f) - 1) sd_f, alpha_t,f = (alpha_ep / #kernels) t* /
  ((t + t*)(t + t* + 1)), t = detection steps since the last resume (restarts at 1).
* An alarm after k_conf consecutive exceedances of one kernel.

Decision after an alarm: B = the next n observations. A = {j : D(B; R_j) <= nu_j}; recall
argmin_{j in A} D(B; R_j), otherwise a new regime with R = B. B is never used to calibrate.

Learning region: the L points after B (new regime: detection paused; recalled regime with
untested pairs: detection keeps running, Fix C). At its end, from S random m-subsets of the
region (seeded by (run seed, regime, visit); the same subsets serve every reference):
1. own scores per kernel f against R_x: sample mean s_f and sample std sd_f (ddof = 1);
2. nu_x = s (s_1 + k_nu sd_1), phi_x = s (s_1 + k_phi sd_1), s = 2m / (n + m),
   k = log(1/alpha) - 1 (5.91 for alpha_nu = 1e-3, 3.61 for alpha_phi = 1e-2);
3. for each untested older regime k: the same subsets scored against R_k (factor 1),
   q = empirical beta-quantile; nu_k <- max(phi_k, min(nu_k, q)); sep = (q >= phi_k);
   det = (q > eta_k,1(1)); T[x][k] = 1 (each ordered pair is tested once).
Fix C: an alarm during a recall region aborts its cross tests; those pairs stay untested.

calib_mode:
* "online" (default): the subset scores are accumulated point by point during the region
  (``OnlineSubsetScorer``), O(n^2 + L(n + d)) per point and reference, bounded memory, and
  nothing left to do at the region end.
* "batch": all subsets are scored in one burst at the region end (``subset_scores``).
Both give the same subsets and the same scores up to floating-point rounding (~1e-13).

Times in every log are one-based observation counts (``model.t``).
"""

import math
import time
from collections import deque

import numpy as np

from model.owcl_pearson import (
    inverse_gram, median_gamma, operator_distance, pearson_score, squared_distances,
    validate_parameters,
)

SCHEMES = ('auto', 'per-point', 'per-subset')


# ---------------------------------------------------------------------------
# Threshold helpers
# ---------------------------------------------------------------------------

def exp_k(p):
    """k = log(1/p) - 1: the p upper quantile of a shifted exponential is mu + k sigma."""
    return math.log(1.0 / p) - 1.0


def alpha_schedule(t, alpha_ep, t_star):
    """alpha_t = alpha_ep t* / ((t + t*)(t + t* + 1)); sum over t >= 1 is alpha_ep t*/(t*+1)."""
    t = np.asarray(t, dtype=float)
    return alpha_ep * t_star / ((t + t_star) * (t + t_star + 1))


def adjust_nu(nu, phi, q_beta):
    """Neyman-Pearson cap: nu <- max(phi, min(nu, Q_beta(cross scores)))."""
    return max(phi, min(nu, q_beta))


# ---------------------------------------------------------------------------
# Scores
# ---------------------------------------------------------------------------

class SlidingWindowScorer:
    """D_lambda(Z ; R) for a sliding window Z of length w against a fixed R.

    Maintains h = K_RZ 1 (unnormalized) and sum(K_ZZ) under single-observation pushes, so a
    push costs O((n + w) d) and a score O(n^2). Exact sums are rebuilt periodically to limit
    drift. The value equals ``pearson_score(Z, R, G, mu_K, gamma)``.
    """

    def __init__(self, kernel, reference, reg_lambda, w):
        self._kernel = kernel                    # kernel(A, B, gamma) -> matrix
        self.R = np.asarray(reference['X'], dtype=float)
        if self.R.ndim == 1:
            self.R = self.R[:, None]
        self.G, self.mu_K = reference['W'], np.asarray(reference['mu_K'], dtype=float)
        self.gamma, self.reg_lambda, self.w = reference['gamma'], reg_lambda, int(w)
        self.mean_K_R = float(np.mean(self.mu_K))
        self.Z = deque()
        self.h_sum = np.zeros(len(self.R))
        self.S_ZZ = 0.0
        self._pushes = 0
        self._rebuild_every = max(self.w, 50)

    @property
    def ready(self):
        return len(self.Z) == self.w

    def push(self, z):
        z = np.atleast_1d(np.asarray(z, dtype=float))
        if len(self.Z) == self.w:
            z_out = self.Z.popleft()
            rest = np.asarray(self.Z) if self.Z else np.empty((0, z.size))
            k_out = self._kernel(z_out, np.vstack([rest, z_out[None, :]]), self.gamma).ravel()
            self.S_ZZ -= 2 * float(np.sum(k_out[:-1])) + float(k_out[-1])
            self.h_sum -= self._kernel(self.R, z_out, self.gamma).ravel()
        rest = np.asarray(self.Z) if self.Z else np.empty((0, z.size))
        k_in = self._kernel(z, np.vstack([rest, z[None, :]]), self.gamma).ravel()
        self.S_ZZ += 2 * float(np.sum(k_in[:-1])) + float(k_in[-1])
        self.h_sum += self._kernel(self.R, z, self.gamma).ravel()
        self.Z.append(z)
        self._pushes += 1
        if self._pushes % self._rebuild_every == 0:
            self._rebuild()

    def _rebuild(self):
        Z = np.asarray(self.Z)
        self.S_ZZ = float(np.sum(self._kernel(Z, Z, self.gamma)))
        self.h_sum = np.sum(self._kernel(self.R, Z, self.gamma), axis=1)

    def score(self):
        if not self.ready:
            raise RuntimeError('Window not full')
        w = self.w
        h = self.h_sum / w
        mmd_squared = self.mean_K_R + self.S_ZZ / (w * w) - 2 * float(np.mean(h))
        return 0.5 * operator_distance(mmd_squared, h - self.mu_K, self.G, self.reg_lambda)


def subset_scores(kernel, reference, reg_lambda, Z, subsets, chunk=None):
    """D_lambda(Z[subset]; R) for every row of `subsets` (S x m indices), in one batch.

    Same formula as ``pearson_score``: 0.5 max(0, (mmd^2 - a^T W a) / lambda), with
    h = mean_j k(R, z_j), mmd^2 = mean(K_R) + mean(K_ZZ[sub, sub]) - 2 mean(h), a = h - mu_K.
    """
    Z = np.asarray(Z, dtype=float)
    Z = Z.reshape(len(Z), -1)
    R = np.asarray(reference['X'], dtype=float)
    R = R.reshape(len(R), -1)
    gamma, W = reference['gamma'], reference['W']
    mu_K = np.asarray(reference['mu_K'], dtype=float)
    K_RZ = kernel(R, Z, gamma)                       # n x L
    K_ZZ = kernel(Z, Z, gamma)                       # L x L
    subsets = np.asarray(subsets)
    S, m = subsets.shape
    if chunk is None:
        chunk = max(1, int(4e6 // (m * m)))
    out = np.empty(S)
    mean_K_R = float(np.mean(mu_K))
    for start in range(0, S, chunk):
        idx = subsets[start:start + chunk]                       # c x m
        H = K_RZ[:, idx].mean(axis=2)                            # n x c
        block = K_ZZ[idx[:, :, None], idx[:, None, :]]           # c x m x m
        zz = block.sum(axis=(1, 2)) / (m * m)
        mmd2 = mean_K_R + zz - 2 * H.mean(axis=0)
        A = H - mu_K[:, None]
        quad = np.einsum('ic,ic->c', A, W @ A)
        out[start:start + len(idx)] = 0.5 * np.maximum(0.0, (mmd2 - quad) / reg_lambda)
    return out


class OnlineSubsetScorer:
    """The subset scores of a region, accumulated point by point, for several references.

    Identity used (RBF kernel, W = (K_R + n lambda I)^-1, mu_K = row means of K_R,
    c = mean K_R): for a subset {z_i} of m points, with a_i = k(R, z_i) - mu_K and
    mu_hat(z) = mean k(R, z),

        D_lambda = max(0, sum_{i,j} h(z_i, z_j) / (2 m^2)),
        h(z_p, z_t) = (1/lambda) [k(z_p, z_t) - mu_hat(z_p) - mu_hat(z_t) + c - a_p^T W a_t],

    which is algebraically ``subset_scores``. Rows of the plan are sorted by position (a
    score does not depend on member order); an inverse map lists, for each position t, the
    subsets containing t and t's rank in each, so the members before t are plan[j, :rank].

    Schemes (picked by memory unless forced):
    * "per-point" (S >= L): keep a_p and mu_hat(z_p) per region point (L x n per reference).
    * "per-subset" (S < L): each subset keeps V_j = sum of a_p over its members so far and
      the sum of their mu_hat (S x n per reference); the cross term is V_j^T W a_t.
    Region points (L x d, shared by all references) are kept for k(z_p, z_t).
    """

    def __init__(self, kernel, references, reg_lambda, subsets, L, scheme='auto'):
        subsets = np.asarray(subsets)
        self.S, self.m = subsets.shape
        if scheme not in SCHEMES:
            raise ValueError(f'scheme must be one of {SCHEMES} (got {scheme!r})')
        self.scheme = ('per-point' if self.S >= L else 'per-subset') if scheme == 'auto' else scheme
        self.kernel, self.lam, self.L, self.t = kernel, float(reg_lambda), int(L), 0
        self.plan = np.sort(subsets, axis=1)                       # S x m, rows sorted
        pos = self.plan.ravel()
        order = np.argsort(pos, kind='stable')
        self.inv_sub = np.repeat(np.arange(self.S), self.m)[order]
        self.inv_rank = np.tile(np.arange(self.m), self.S)[order]
        self.inv_start = np.searchsorted(pos[order], np.arange(self.L + 1))
        self.Z = None                                              # L x d, shared
        self.refs = []
        for ref in references:
            R = np.asarray(ref['X'], dtype=float)
            R = R.reshape(len(R), -1)
            mu_K = np.asarray(ref['mu_K'], dtype=float)
            n = len(R)
            st = dict(R=R, W=np.asarray(ref['W'], dtype=float), mu_K=mu_K, gamma=ref['gamma'],
                      c=float(np.mean(mu_K)), acc=np.zeros(self.S))
            if self.scheme == 'per-point':
                st.update(A=np.empty((self.L, n)), mu_hat=np.empty(self.L))
            else:
                st.update(V=np.zeros((self.S, n)), msum=np.zeros(self.S))
            self.refs.append(st)

    def push(self, z):
        z = np.atleast_1d(np.asarray(z, dtype=float)).ravel()
        t = self.t
        if self.Z is None:
            self.Z = np.empty((self.L, len(z)))
        self.Z[t] = z
        s0, s1 = self.inv_start[t], self.inv_start[t + 1]
        subs, ranks = self.inv_sub[s0:s1], self.inv_rank[s0:s1]
        idx = self.plan[subs]                                      # k x m positions
        mask = np.arange(self.m)[None, :] < ranks[:, None]         # earlier members
        idx_safe = np.where(mask, idx, 0)
        zt = z[None, :]
        for st in self.refs:
            kz = self.kernel(st['R'], zt, st['gamma'])[:, 0]       # n
            a = kz - st['mu_K']
            muh = float(kz.mean())
            g = st['W'] @ a                                        # O(n^2)
            kzz = float(self.kernel(zt, zt, st['gamma'])[0, 0])
            diag = (kzz - 2 * muh + st['c'] - float(a @ g)) / self.lam
            if t > 0 and len(subs):
                kp = self.kernel(self.Z[:t], zt, st['gamma'])[:, 0]          # t
                if self.scheme == 'per-point':
                    row = np.zeros(self.L)
                    row[:t] = (kp - st['mu_hat'][:t] - muh + st['c'] - st['A'][:t] @ g) / self.lam
                    pair = np.where(mask, row[idx_safe], 0.0).sum(axis=1)
                else:
                    kfull = np.zeros(self.L)
                    kfull[:t] = kp
                    ksum = np.where(mask, kfull[idx_safe], 0.0).sum(axis=1)
                    pair = (ksum - st['msum'][subs] - ranks * muh + ranks * st['c']
                            - st['V'][subs] @ g) / self.lam
                st['acc'][subs] += diag + 2 * pair
            else:
                st['acc'][subs] += diag
            if self.scheme == 'per-point':
                st['A'][t], st['mu_hat'][t] = a, muh
            else:
                st['V'][subs] += a
                st['msum'][subs] += muh
        self.t += 1

    def scores(self):
        """Subset scores per reference, in the row order of the subsets given."""
        if self.t != self.L:
            raise RuntimeError(f'region incomplete: {self.t} of {self.L} points')
        return [np.maximum(0.0, st['acc'] / (2.0 * self.m * self.m)) for st in self.refs]

    def predicted_bytes(self):
        """Temporary memory per reference and for the shared index (float64 / int64)."""
        n = len(self.refs[0]['R']) if self.refs else 0
        per_ref = (self.L * n + self.L if self.scheme == 'per-point' else self.S * n + self.S) + self.S
        shared = 3 * self.S * self.m + self.L + 1                  # plan + inverse map + starts
        return dict(per_reference=8 * per_ref, shared_index=8 * shared)


# ---------------------------------------------------------------------------
# Model
# ---------------------------------------------------------------------------

class SubAdaptivePearsonOWRCPD:
    """Open-world change detection with subsampling-calibrated per-regime thresholds.

    Streaming interface of ``PearsonOWRCPD``: ``update(x)``, ``t``, ``n``,
    ``global_changepoints``, ``recognition_log``, ``regime_log``, ``pearson_div_scores``,
    ``regimes``. There are no global thresholds (``eta`` and ``nu`` are None);
    ``threshold_log`` holds the kernel-1 detection threshold at each step (NaN when paused).

    Parameters
    ----------
    n, m, k_conf : representative / batch length, detection window (n > m), confirmations.
    L : learning-region length (>= m).
    alpha_ep : episode false-alarm level, split equally over the detection kernels.
    alpha_nu, alpha_phi : recognition levels (k = log(1/alpha) - 1).
    beta : Neyman-Pearson cap level (empirical quantile of the cross scores).
    t_star : offset of the time-uniform schedule (default n).
    reg_lambda, gamma, factor, normalize_distance : as in ``PearsonOWRCPD`` (median heuristic
        always on; gamma is its fallback).
    det_factors : bandwidth factors of the detection kernels (default (1, 8)); the first must
        equal ``factor`` and is the recognition kernel.
    n_subsets : S, the number of random m-subsets of the region.
    seed : run seed; subsets use default_rng([seed, regime, visit]).
    calib_mode : "online" (default) or "batch" (see the module docstring).
    online_scheme : "auto", "per-point" or "per-subset" (online mode only).
    record_timing : record the time per region point and at each region end.
    """

    def __init__(self, n, m, k_conf, L, alpha_ep=1e-3, alpha_nu=1e-3, alpha_phi=1e-2, beta=0.05,
                 t_star=None, reg_lambda=0.1, gamma=0.1, factor=1.0, normalize_distance=False,
                 det_factors=(1.0, 8.0), n_subsets=500, seed=0, calib_mode='online',
                 online_scheme='auto', record_timing=False, verbose=True):
        validate_parameters(n, m, k_conf, gamma, factor, reg_lambda)
        if not n > m:
            raise ValueError(f'Window lengths must satisfy n > m (got n={n}, m={m})')
        for name, value in (('alpha_nu', alpha_nu), ('alpha_phi', alpha_phi), ('beta', beta),
                            ('alpha_ep', alpha_ep)):
            if not (isinstance(value, (float, int, np.floating, np.integer)) and 0 < value < 1):
                raise ValueError(f'{name} must lie in (0, 1) (got {value!r})')
        if alpha_nu > alpha_phi:
            raise ValueError('alpha_nu must not exceed alpha_phi (so that phi <= nu)')
        if not isinstance(L, (int, np.integer)) or isinstance(L, (bool, np.bool_)) or L < m:
            raise ValueError(f'L must be an integer >= m to draw m-subsets (got L={L!r}, m={m})')
        det_factors = tuple(float(f) for f in det_factors)
        if not det_factors or det_factors[0] != float(factor) or len(set(det_factors)) != len(det_factors) \
                or any(f <= 0 for f in det_factors):
            raise ValueError(f'det_factors must be distinct positive values starting with factor={factor} '
                             f'(got {det_factors!r})')
        t_star = n if t_star is None else t_star
        if not isinstance(t_star, (int, np.integer)) or t_star < 1:
            raise ValueError(f't_star must be a positive integer (got {t_star!r})')
        if not isinstance(n_subsets, (int, np.integer)) or n_subsets < 2:
            raise ValueError(f'n_subsets must be an integer >= 2 (got {n_subsets!r})')
        if calib_mode not in ('online', 'batch'):
            raise ValueError(f'calib_mode must be "online" or "batch" (got {calib_mode!r})')
        if online_scheme not in SCHEMES:
            raise ValueError(f'online_scheme must be one of {SCHEMES} (got {online_scheme!r})')

        self.n, self.m, self.k_conf, self.L = n, m, k_conf, int(L)
        self.alpha_ep, self.alpha_nu, self.alpha_phi, self.beta = alpha_ep, alpha_nu, alpha_phi, beta
        self.t_star = int(t_star)
        self.reg_lambda = reg_lambda
        self.gamma = gamma                   # bandwidth of the current regime (kernel 1)
        self.initial_gamma = gamma
        self.factor = factor
        self.dynamic_gamma = True
        self.normalize_distance = normalize_distance
        self.det_factors = det_factors
        self.n_subsets = int(n_subsets)
        self.seed = int(seed)
        self.shrink = 2 * m / (n + m)        # s: m-subset scale -> n-batch scale
        self.calib_mode, self.online_scheme = calib_mode, online_scheme
        self.record_timing = record_timing
        self.verbose = verbose
        self.eta = None                      # no global thresholds
        self.nu = None

        # Streaming state
        self.t = 0
        self.state = 'INIT_REGIME'
        self.buffer = []                     # INIT: first n observations; then B
        self.active_regime_id = -1
        self._detector = None                # factor -> SlidingWindowScorer (window m)
        self._region = None
        self._steps = 0                      # detection steps since the last resume
        self._recent = {}                    # factor -> deque of (score, threshold), last k_conf
        self._consec = {}                    # factor -> consecutive exceedances
        self._visits = {}                    # regime -> number of regions run so far

        # Memory
        self.regimes = []
        self.pairs = {}                      # (x, k) -> {'T', 'sep', 'det', ...}

        # Outputs
        self.global_changepoints = []
        self.pearson_div_scores = []
        self.regime_log = []
        self.recognition_log = []
        self.threshold_log = []
        self.nu_adjustments = []             # every application of the Neyman-Pearson cap
        self.region_log = []                 # learning regions
        self.calibration_log = []            # subset statistics and thresholds per calibration
        self.abort_log = []                  # Fix C: cross tests aborted by an alarm
        self.alarm_log = []                  # every alarm: scores and thresholds of the run
        self.resume_log = []                 # times detection resumed (t restarts)
        self.timing = dict(region_point=[], region_end=[], schemes=[])

    # -- kernel / scores ---------------------------------------------------------
    def _rbf_kernel(self, X, Y, gamma_override=None):
        g = self.gamma if gamma_override is None else gamma_override
        return np.exp(-g * squared_distances(X, Y, normalize=self.normalize_distance))

    def _kernel(self, X, Y, gamma):
        return self._rbf_kernel(X, Y, gamma_override=gamma)

    def score(self, Z, regime):
        """D_lambda(Z ; R_regime) with the regime's kernel 1, via ``pearson_score``."""
        return pearson_score(self, Z, regime['X'], regime['W'], regime['mu_K'], regime['gamma'])

    def _make_regime(self, X):
        X = np.asarray(X, dtype=float)
        distances = squared_distances(X, X, normalize=self.normalize_distance)
        gamma = median_gamma(distances, self.factor, self.initial_gamma)
        K = np.exp(-gamma * distances)
        regime = {'X': X, 'W': inverse_gram(K, self.reg_lambda), 'mu_K': np.mean(K, axis=1),
                  'gamma': gamma, 'nu': None, 'phi': None, 'eta': None, 'nu_initial': None,
                  'created': self.t, 'calibrated_at': None, 'views': {}}
        for f in self.det_factors[1:]:
            gamma_f = median_gamma(distances, f, self.initial_gamma)
            K = np.exp(-gamma_f * distances)
            regime['views'][f] = {'X': X, 'W': inverse_gram(K, self.reg_lambda),
                                  'mu_K': np.mean(K, axis=1), 'gamma': gamma_f}
        return regime

    def _view(self, regime, f):
        """The reference (X, W, mu_K, gamma) of a regime under detection factor f."""
        return regime if f == self.det_factors[0] else regime['views'][f]

    # -- thresholds --------------------------------------------------------------
    def eta_at(self, regime_id, t, f=None):
        """Detection threshold of kernel f (default: kernel 1) at step t >= 1 after a resume."""
        regime = self.regimes[regime_id]
        f = self.det_factors[0] if f is None else f
        share = self.alpha_ep / len(self.det_factors)
        alpha = share * self.t_star / ((t + self.t_star) * (t + self.t_star + 1))
        return regime['sub_mean'][f] + exp_k(alpha) * regime['sub_sd'][f]

    # -- logging -----------------------------------------------------------------
    def _say(self, message):
        if self.verbose:
            print(message)

    def regime_summary(self):
        """Per-regime thresholds, subset statistics, creation time and adjustments."""
        return [dict(regime=i, created=r['created'], calibrated_at=r['calibrated_at'],
                     gamma=r['gamma'],
                     gamma_by_factor={str(f): v['gamma'] for f, v in r['views'].items()},
                     nu_initial=r['nu_initial'], nu=r['nu'], phi=r['phi'], eta=r['eta'],
                     eta_by_factor={str(f): v for f, v in r.get('eta_by_factor', {}).items()},
                     mu_m=r.get('mu_m'), sigma_m=r.get('sigma_m'),
                     sub_mean={str(f): v for f, v in r.get('sub_mean', {}).items()},
                     sub_sd={str(f): v for f, v in r.get('sub_sd', {}).items()},
                     L_used=r.get('L_used'),
                     adjustments=[a for a in self.nu_adjustments if a['regime'] == i])
                for i, r in enumerate(self.regimes)]

    def pair_summary(self):
        return [dict(data_regime=x, reference_regime=k, **flags)
                for (x, k), flags in sorted(self.pairs.items())]

    # -- phase transitions -------------------------------------------------------
    def _resume(self):
        self.state = 'ACTIVE'
        self._steps = 0
        self._recent = {f: deque(maxlen=self.k_conf) for f in self.det_factors}
        self._consec = {f: 0 for f in self.det_factors}
        self.resume_log.append(dict(time=self.t, regime=self.active_regime_id))

    def _recognize(self):
        B = np.asarray(self.buffer, dtype=float)
        scores = [float(self.score(B, regime)) for regime in self.regimes]
        accepted = [j for j, d in enumerate(scores) if d <= self.regimes[j]['nu']]
        for j, d in enumerate(scores):
            self._say(f'    - vs regime {j}: D={d:.4f} (nu_{j}={self.regimes[j]["nu"]:.4f})')
        if accepted:
            x, is_new = min(accepted, key=lambda j: scores[j]), False
            self._say(f'  -> recall regime {x}')
        else:
            x, is_new = len(self.regimes), True
            self.regimes.append(self._make_regime(B))
            self._say(f'  -> new regime {x}')
        self.recognition_log.append(dict(
            time=self.t, regime=int(x), is_new=is_new, alarm_time=self.global_changepoints[-1],
            batch_start=self.t - self.n, batch_end=self.t, gamma=self.regimes[x]['gamma'],
            scores=scores, accepted=accepted))
        self._start_regime(x, is_new)

    def _start_regime(self, x, is_new):
        """After a decision: a learning region (new regime, or untested pairs) or a resume."""
        regime = self.regimes[x]
        self.active_regime_id = x
        self.gamma = regime['gamma']
        self._detector = {f: SlidingWindowScorer(self._kernel, self._view(regime, f),
                                                 self.reg_lambda, self.m)
                          for f in self.det_factors}
        cross = [k for k in range(len(self.regimes))
                 if k != x and not self.pairs.get((x, k), {}).get('T', 0)]
        if not is_new and not cross:
            self._resume()
            self._say(f'  -> resume detection on regime {x} (no learning region)')
            return
        kind = ('calibration+cross-test' if is_new and cross
                else 'calibration' if is_new else 'cross-test (parallel)')
        visit = self._visits.get(x, 0)
        self._visits[x] = visit + 1
        region = dict(regime=x, is_new=is_new, cross=cross, count=0, visit=visit,
                      parallel=not is_new, points=None, online=None, refs=None, keys=[],
                      log=dict(regime=x, kind=kind, start=self.t + 1, end=None,
                               planned_end=self.t + self.L, cross_tested=list(cross),
                               completed=False, paused=bool(is_new), aborted=False,
                               calib_mode=self.calib_mode))
        refs = []
        if is_new:
            for f in self.det_factors:
                refs.append(self._view(regime, f))
                region['keys'].append(('own', f))
        for k in cross:
            refs.append(self.regimes[k])
            region['keys'].append(('cross', k))
        if self.calib_mode == 'online':
            subsets = self.draw_subsets(x, visit, self.L)
            region['online'] = OnlineSubsetScorer(self._kernel, refs, self.reg_lambda, subsets,
                                                  self.L, self.online_scheme)
            region['log']['online_scheme'] = region['online'].scheme
            self.timing['schemes'].append(region['online'].scheme)
        else:
            region['points'], region['refs'] = [], refs
        self._region = region
        self.region_log.append(region['log'])
        if is_new:
            self.state = 'LEARN'
            self._say(f'  -> learning region [{self.t + 1}, {self.t + self.L}] for regime {x}: '
                      f'{kind}' + (f' (cross-test vs {cross})' if cross else ''))
        else:
            self._resume()             # Fix C: detection runs during the cross-test region
            self._say(f'  -> resume detection on regime {x}; parallel cross-test vs {cross} '
                      f'over [{self.t + 1}, {self.t + self.L}]')

    # -- learning region ---------------------------------------------------------
    def _push_region(self, z):
        region = self._region
        t0 = time.perf_counter() if self.record_timing else None
        if region['online'] is not None:
            region['online'].push(z)
        else:
            region['points'].append(np.atleast_1d(np.asarray(z, dtype=float)))
        if t0 is not None:
            self.timing['region_point'].append(time.perf_counter() - t0)
        region['count'] += 1
        if region['count'] == self.L:
            self._finish_region()

    def _feed_region(self, z):
        """New-regime region (detection paused); its points count toward the detection window."""
        for det in self._detector.values():
            det.push(z)
        self._push_region(z)

    def draw_subsets(self, regime_index, visit, L=None):
        L = self.L if L is None else L
        rng = np.random.default_rng([self.seed, int(regime_index), int(visit)])
        return np.stack([rng.choice(L, size=self.m, replace=False) for _ in range(self.n_subsets)])

    def _finish_region(self):
        t0 = time.perf_counter() if self.record_timing else None
        region, x = self._region, self._region['regime']
        if region['online'] is not None:
            scores = region['online'].scores()
        else:
            Z = np.asarray(region['points'], dtype=float)
            subsets = self.draw_subsets(x, region['visit'], len(Z))
            scores = [subset_scores(self._kernel, ref, self.reg_lambda, Z, subsets)
                      for ref in region['refs']]
        self.calibrate_from_scores(x, dict(zip(region['keys'], scores)), region['cross'],
                                   own=region['is_new'])
        region['log'].update(end=self.t, completed=True)
        self._region = None
        if not region['parallel']:
            self._resume()
        if t0 is not None:
            self.timing['region_end'].append(time.perf_counter() - t0)

    def calibrate_from_scores(self, x, scores, cross, own=True):
        """Thresholds of regime x (if own) and the cross caps/flags, from the subset scores.

        scores: {('own', f): own scores per kernel f, ('cross', k): scores against R_k}.
        """
        regime = self.regimes[x]
        if own:
            stats = {f: (float(np.mean(scores[('own', f)])),
                         float(np.std(scores[('own', f)], ddof=1))) for f in self.det_factors}
            s_mean, s_sd = stats[self.det_factors[0]]
            regime.update(sub_mean={f: v[0] for f, v in stats.items()},
                          sub_sd={f: v[1] for f, v in stats.items()},
                          L_used=self.L, subsets=self.n_subsets)
            regime['nu'] = self.shrink * (s_mean + exp_k(self.alpha_nu) * s_sd)
            regime['phi'] = self.shrink * (s_mean + exp_k(self.alpha_phi) * s_sd)
            regime['nu_initial'] = regime['nu']
            regime['mu_m'], regime['sigma_m'] = s_mean, s_sd
            regime['eta'] = self.eta_at(x, 1)                      # kernel 1, t = 1 (det flags)
            regime['eta_by_factor'] = {f: self.eta_at(x, 1, f) for f in self.det_factors}
            regime['calibrated_at'] = self.t
            self.calibration_log.append(dict(
                time=self.t, regime=x, reference=x, kind='null', L_used=self.L,
                subsets=self.n_subsets, mean={str(f): v[0] for f, v in stats.items()},
                sd={str(f): v[1] for f, v in stats.items()}, nu=regime['nu'], phi=regime['phi'],
                eta1={str(f): v for f, v in regime['eta_by_factor'].items()}))
            self._say(f'  [t={self.t}] regime {x} calibrated: nu={regime["nu"]:.4g}, '
                      f'phi={regime["phi"]:.4g}, eta(1) by factor='
                      f'{ {f: round(v, 5) for f, v in regime["eta_by_factor"].items()} }')
        for k in cross:
            ref = self.regimes[k]
            sc = scores[('cross', k)]
            q = float(np.quantile(sc, self.beta))
            old = ref['nu']
            ref['nu'] = adjust_nu(old, ref['phi'], q)
            separable = bool(q >= ref['phi'])
            detectable = bool(q > self.eta_at(k, 1))
            self.pairs[(x, k)] = dict(T=1, sep=separable, det=detectable, time=self.t,
                                      q_beta=q, L_used=self.L)
            self.nu_adjustments.append(dict(time=self.t, regime=k, source=x, old=old, new=ref['nu'],
                                            q_beta=q, changed=bool(ref['nu'] != old)))
            self.calibration_log.append(dict(time=self.t, regime=x, reference=k, kind='cross',
                                             L_used=self.L, q_beta=q,
                                             cross_mean=float(np.mean(sc)),
                                             cross_sd=float(np.std(sc, ddof=1))))
            self._say(f'  [t={self.t}] pair ({x}->{k}): q_beta={q:.4g}, nu_{k} {old:.4g} -> '
                      f'{ref["nu"]:.4g}, sep={separable}, det={detectable}')

    def _abort_parallel(self):
        """Fix C: an alarm during a recall region drops its cross tests (pairs stay untested)."""
        region = self._region
        region['log'].update(end=self.t, completed=False, aborted=True, aborted_at=self.t)
        self.abort_log.append(dict(time=self.t, regime=region['regime'],
                                   pairs=list(region['cross']), points=region['count']))
        self._say(f'  [t={self.t}] parallel cross-test of regime {region["regime"]} aborted '
                  f'after {region["count"]} points; pairs {region["cross"]} stay untested')
        self._region = None

    # -- detection ---------------------------------------------------------------
    def _alarm_now(self, regime, factor):
        recent = self._recent[factor]
        self.global_changepoints.append(self.t)
        self.alarm_log.append(dict(
            time=self.t, regime=regime, steps_since_resume=self._steps, source='detection',
            scale=self.m, factor=factor,
            scores=[v for v, _ in recent], thresholds=[h for _, h in recent]))
        self.buffer = []
        self._detector = None
        self.state = 'COLLECT_B'

    def _detect(self):
        """One detection step with every kernel. Returns (score, eta) of kernel 1 and the
        kernel that confirmed an alarm (or None)."""
        x = self.active_regime_id
        f0 = self.det_factors[0]
        if self._detector[f0].ready:
            self._steps += 1
        if self._steps == 0:
            return np.nan, np.nan, None
        score_1 = threshold_1 = np.nan
        fired = None
        for f in self.det_factors:
            det = self._detector[f]
            if not det.ready:
                continue
            score = det.score()
            threshold = self.eta_at(x, self._steps, f)
            if f == f0:
                score_1, threshold_1 = score, threshold
            self._consec[f] = self._consec[f] + 1 if score > threshold else 0
            self._recent[f].append((float(score), float(threshold)))
            if fired is None and self._consec[f] >= self.k_conf:
                fired = f
        return score_1, threshold_1, fired

    # -- streaming ---------------------------------------------------------------
    def update(self, x):
        """Process one observation; return the kernel-1 detection score (NaN if none)."""
        self.t += 1
        x = np.atleast_1d(np.asarray(x, dtype=float))
        score, threshold = np.nan, np.nan

        if self.state == 'INIT_REGIME':
            self.buffer.append(x)
            self.regime_log.append(-1)
            if len(self.buffer) == self.n:
                B = np.asarray(self.buffer)
                self.regimes.append(self._make_regime(B))
                self.recognition_log.append(dict(
                    time=self.t, regime=0, is_new=True, alarm_time=None, batch_start=0,
                    batch_end=self.t, gamma=self.regimes[0]['gamma'], scores=[], accepted=[]))
                self.buffer = []
                self._start_regime(0, True)

        elif self.state == 'COLLECT_B':
            self.buffer.append(x)
            self.regime_log.append(-1)
            if len(self.buffer) == self.n:
                self._say(f'\n  [Recognition @ t={self.t}]')
                self._recognize()
                self.buffer = []

        elif self.state == 'LEARN':
            self.regime_log.append(self.active_regime_id)
            self._feed_region(x)

        elif self.state == 'ACTIVE':
            self.regime_log.append(self.active_regime_id)
            for det in self._detector.values():
                det.push(x)
            score, threshold, fired = self._detect()
            if fired is not None:
                regime = self.active_regime_id
                self._say(f'\nTime {self.t}: *** CHANGE CONFIRMED *** (factor {fired:g}, '
                          f'regime {regime})')
                self._alarm_now(regime, fired)
                if self._region is not None:
                    self._abort_parallel()
            if self.state == 'ACTIVE' and self._region is not None:
                self._push_region(x)

        self.pearson_div_scores.append(score)
        self.threshold_log.append(threshold)
        return score
