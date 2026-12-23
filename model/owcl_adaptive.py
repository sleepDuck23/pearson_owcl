"""Adaptive Pearson: open-world change detection with per-regime thresholds.

Every regime learns its own thresholds from its own data, so there are no global detection
or recognition thresholds to tune. The score is the Pearson score of ``model.owcl_pearson``.

Per regime x the model stores a fixed representative R_x (n observations), one RBF bandwidth
gamma_x = bandwidth_factor / (2 s_x), with s_x the median squared pairwise distance in R_x
(floor 1e-5), and G_x = (K_R + n lambda I)^-1. This single kernel is used for detection,
calibration, recognition and the cap; nothing is replaced after creation. A recalled regime
reuses its stored G.

Building a new regime without a full inverse: the squared distances within B are accumulated
point by point while B arrives. When B is complete, the median gives gamma_x, and K_R and mu_K
follow from the stored distances. G_x is then built by Schur updates (``schur_append``), adding
one point of R_x at a time with n lambda for the final n from the first update on; each update
costs O(r^2), and delta = 1 + n lambda - v^T G v >= n lambda.

Detection (time-uniform schedule):
* Score the last m observations against R_cur.
* eta_x(t) = mean_x + (log(1/alpha_t) - 1) sd_x, with
  alpha_t = alpha_ep t* / ((t + t*)(t + t* + 1)), t = detection steps since the last resume.
* An alarm after k_conf consecutive exceedances.

Decision after an alarm: B = the next n observations. A = {j : D(B; R_j) <= nu_j}; recall
argmin_{j in A} D(B; R_j), otherwise a new regime with R = B. B is never used to calibrate.

Learning region: the L points after B (new regime: detection paused; recalled regime with
untested pairs: detection keeps running). From S random m-subsets of the region (seeded by
(run seed, regime, visit); the same subsets serve every reference):
1. own scores against R_x: sample mean and sample std (ddof = 1); they set eta_x;
2. nu_x = s (mean + k_nu sd), phi_x = s (mean + k_phi sd), s = 2m / (n + m),
   k = log(1/alpha) - 1 (5.91 for alpha_nu = 1e-3, 3.61 for alpha_phi = 1e-2);
3. for each untested older regime k: the same subsets scored against R_k,
   q = empirical beta-quantile; nu_k <- max(phi_k, min(nu_k, q)); sep = (q >= phi_k);
   det = (q > eta_k(1)); T[x][k] = 1 (each ordered pair is tested once).
An alarm during a recall region aborts its cross tests; those pairs stay untested.

The subset scores are accumulated point by point during the region (``OnlineSubsetScorer``),
so nothing is left to compute at the region end. Schedule of a new regime's region, with
h = floor(L/2):
* arrivals 1..h: up to ceil(n/h) Schur updates of G_x each, until G_x is complete; each point
  z_t is stored with a(z_t) = k(R_x, z_t) - mu_K, and its own scores wait;
* arrivals h+1..L: up to two waiting points per arrival are scored against R_x, in arrival
  order (g = G_x a(z), the pair values h, the running subset sums), which clears the queue by L;
* older regimes (cross tests) already have their G and are scored from arrival 1.
``subset_scores`` computes the same scores in one batch; it is the reference the tests check
the online computation against.

Times in every log are one-based observation counts (``model.t``).
"""

import math
from collections import deque

import numpy as np

from model.owcl_pearson import (
    median_gamma, operator_distance, pearson_score, squared_distances, validate_parameters,
)

SCHEMES = ('auto', 'per-point', 'per-subset')
FALLBACK_GAMMA = 0.1         # bandwidth if a representative has fewer than two points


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
# Gram inverse by Schur updates
# ---------------------------------------------------------------------------

def schur_append(G, r, K, n_lambda):
    """Grow G = (K[:r, :r] + n_lambda I)^-1, held in G[:r, :r], to r + 1 points, in place.

    v = K[:r, r], u = G v, delta = K[r, r] + n_lambda - v^T u (= 1 + n lambda - v^T u for an
    RBF kernel), and
        G_new = [[G + u u^T / delta, -u / delta], [-u^T / delta, 1 / delta]].
    n_lambda is the final n times lambda from the first update on. G must be (n x n) storage.
    Returns delta (>= n_lambda in exact arithmetic, since K is positive semi-definite).
    """
    v = K[:r, r]
    u = G[:r, :r] @ v
    delta = float(K[r, r] + n_lambda - v @ u)
    if r:
        G[:r, :r] += np.outer(u, u) / delta
        G[:r, r] = G[r, :r] = -u / delta
    G[r, r] = 1.0 / delta
    return delta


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
        self.reference = reference               # G = reference['W'] is read when scoring
        self.mu_K = np.asarray(reference['mu_K'], dtype=float)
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
        return 0.5 * operator_distance(mmd_squared, h - self.mu_K, self.reference['W'],
                                       self.reg_lambda)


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

    Identity used (RBF kernel, G = (K_R + n lambda I)^-1, mu_K = row means of K_R,
    c = mean K_R): for a subset {z_i} of m points, with a_i = k(R, z_i) - mu_K and
    mu_hat(z) = mean k(R, z),

        D_lambda = max(0, sum_{i,j} h(z_i, z_j) / (2 m^2)),
        h(z_p, z_t) = (1/lambda) [k(z_p, z_t) - mu_hat(z_p) - mu_hat(z_t) + c - a_p^T G a_t],

    which is algebraically ``subset_scores``. Rows of the plan are sorted by position (a
    score does not depend on member order); an inverse map lists, for each position t, the
    subsets containing t and t's rank in each, so the members before t are plan[j, :rank].

    Each reference processes the region points in arrival order. A reference listed in
    ``deferred`` (a new regime whose G is still being built) only stores a(z_t) and mu_hat(z_t)
    on arrival; ``advance`` processes its pending points later, once its G is complete. The
    other references are processed on arrival. G is read from ``reference['W']`` when a point
    is processed.

    Schemes (picked by memory unless forced):
    * "per-point" (S >= L): keep a_p and mu_hat(z_p) per region point (L x n per reference).
    * "per-subset" (S < L): each subset keeps V_j = sum of a_p over its members so far and
      the sum of their mu_hat (S x n per reference); the cross term is V_j^T G a_t.
    Region points (L x d, shared by all references) are kept for k(z_p, z_t). A deferred
    reference also holds its pending a vectors (at most L x n).
    """

    def __init__(self, kernel, references, reg_lambda, subsets, L, scheme='auto', deferred=()):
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
        for i, ref in enumerate(references):
            R = np.asarray(ref['X'], dtype=float)
            R = R.reshape(len(R), -1)
            mu_K = np.asarray(ref['mu_K'], dtype=float)
            n = len(R)
            st = dict(ref=ref, R=R, mu_K=mu_K, gamma=ref['gamma'], c=float(np.mean(mu_K)),
                      acc=np.zeros(self.S), done=0, deferred=i in deferred, pending=deque())
            if self.scheme == 'per-point':
                st.update(A=np.empty((self.L, n)), mu_hat=np.empty(self.L))
            else:
                st.update(V=np.zeros((self.S, n)), msum=np.zeros(self.S))
            self.refs.append(st)

    def push(self, z):
        """Store the next region point; process it now for every reference not deferred."""
        z = np.atleast_1d(np.asarray(z, dtype=float)).ravel()
        if self.Z is None:
            self.Z = np.empty((self.L, len(z)))
        self.Z[self.t] = z
        self.t += 1
        for st in self.refs:
            kz = self.kernel(st['R'], z[None, :], st['gamma'])[:, 0]       # n
            a, muh = kz - st['mu_K'], float(kz.mean())
            if st['deferred']:
                st['pending'].append((a, muh))
            else:
                self._process(st, a, muh)

    def pending(self, index):
        return len(self.refs[index]['pending'])

    def advance(self, index, count):
        """Process up to `count` pending points of a deferred reference, in arrival order."""
        st = self.refs[index]
        for _ in range(min(count, len(st['pending']))):
            self._process(st, *st['pending'].popleft())

    def _process(self, st, a, muh):
        t = st['done']
        z = self.Z[t]
        s0, s1 = self.inv_start[t], self.inv_start[t + 1]
        subs, ranks = self.inv_sub[s0:s1], self.inv_rank[s0:s1]
        idx = self.plan[subs]                                      # k x m positions
        mask = np.arange(self.m)[None, :] < ranks[:, None]         # earlier members
        idx_safe = np.where(mask, idx, 0)
        zt = z[None, :]
        g = st['ref']['W'] @ a                                     # O(n^2)
        kzz = float(self.kernel(zt, zt, st['gamma'])[0, 0])
        diag = (kzz - 2 * muh + st['c'] - float(a @ g)) / self.lam
        if t > 0 and len(subs):
            kp = self.kernel(self.Z[:t], zt, st['gamma'])[:, 0]              # t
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
        st['done'] += 1

    def scores(self):
        """Subset scores per reference, in the row order of the subsets given."""
        if self.t != self.L or any(st['done'] != self.L for st in self.refs):
            raise RuntimeError(f'region incomplete: {self.t} of {self.L} points received, '
                               f'{[st["done"] for st in self.refs]} processed')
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

class AdaptiveOWRCPD:
    """Open-world change detection with per-regime thresholds learned from each regime.

    Streaming interface of ``PearsonOWRCPD``: ``update(x)``, ``t``, ``n``,
    ``global_changepoints``, ``recognition_log``, ``regime_log``, ``pearson_div_scores``,
    ``regimes``. There are no global thresholds (``eta`` and ``nu`` are None);
    ``threshold_log`` holds the detection threshold at each step (NaN when paused).

    Parameters
    ----------
    n, m, k_conf : representative / batch length, detection window (n > m), confirmations.
    L : learning-region length (>= m).
    bandwidth_factor : gamma_x = bandwidth_factor / (2 s_x), s_x = median squared pairwise
        distance in R_x. One value for all regimes.
    alpha_ep : episode false-alarm level of the detection schedule.
    alpha_nu, alpha_phi : recognition levels (k = log(1/alpha) - 1).
    beta : Neyman-Pearson cap level (empirical quantile of the cross scores).
    t_star : offset of the time-uniform schedule (default n).
    reg_lambda : Pearson regularization lambda.
    n_subsets : S, the number of random m-subsets of the region.
    seed : run seed; subsets use default_rng([seed, regime, visit]).
    online_scheme : "auto", "per-point" or "per-subset" (see ``OnlineSubsetScorer``).
    """

    def __init__(self, n, m, k_conf, L, bandwidth_factor=2.0, alpha_ep=1e-3, alpha_nu=1e-3,
                 alpha_phi=1e-2, beta=0.05, t_star=None, reg_lambda=0.1, n_subsets=500, seed=0,
                 online_scheme='auto', verbose=True):
        bandwidth_factor = float(bandwidth_factor)
        validate_parameters(n, m, k_conf, FALLBACK_GAMMA, bandwidth_factor, reg_lambda)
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
        t_star = n if t_star is None else t_star
        if not isinstance(t_star, (int, np.integer)) or t_star < 1:
            raise ValueError(f't_star must be a positive integer (got {t_star!r})')
        if not isinstance(n_subsets, (int, np.integer)) or n_subsets < 2:
            raise ValueError(f'n_subsets must be an integer >= 2 (got {n_subsets!r})')
        if online_scheme not in SCHEMES:
            raise ValueError(f'online_scheme must be one of {SCHEMES} (got {online_scheme!r})')

        self.n, self.m, self.k_conf, self.L = n, m, k_conf, int(L)
        self.bandwidth_factor = bandwidth_factor
        self.alpha_ep, self.alpha_nu, self.alpha_phi, self.beta = alpha_ep, alpha_nu, alpha_phi, beta
        self.t_star = int(t_star)
        self.reg_lambda = reg_lambda
        self.gamma = FALLBACK_GAMMA          # bandwidth of the current regime
        self.n_subsets = int(n_subsets)
        self.seed = int(seed)
        self.shrink = 2 * m / (n + m)        # s: m-subset scale -> n-batch scale
        self.online_scheme = online_scheme
        self.verbose = verbose
        self.eta = None                      # no global thresholds
        self.nu = None

        # Streaming state
        self.t = 0
        self.state = 'INIT_REGIME'
        self.buffer = []                     # INIT: first n observations; then B
        self._distances = None               # squared distances within the buffer, filled online
        self.active_regime_id = -1
        self._detector = None                # SlidingWindowScorer (window m)
        self._region = None
        self._steps = 0                      # detection steps since the last resume
        self._recent = deque(maxlen=k_conf)  # (score, threshold) of the last k_conf steps
        self._consec = 0                     # consecutive exceedances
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
        self.abort_log = []                  # cross tests aborted by an alarm
        self.alarm_log = []                  # every alarm: scores and thresholds of the run
        self.resume_log = []                 # times detection resumed (t restarts)

    # -- kernel / scores ---------------------------------------------------------
    def _rbf_kernel(self, X, Y, gamma_override=None):
        g = self.gamma if gamma_override is None else gamma_override
        return np.exp(-g * squared_distances(X, Y))

    def _kernel(self, X, Y, gamma):
        return self._rbf_kernel(X, Y, gamma_override=gamma)

    def score(self, Z, regime):
        """D_lambda(Z ; R_regime) via ``pearson_score``."""
        return pearson_score(self, Z, regime['X'], regime['W'], regime['mu_K'], regime['gamma'])

    def _buffer_append(self, x):
        """Add x to the buffer and its squared distances to the earlier buffer points."""
        i = len(self.buffer)
        if i == 0:
            self._distances = np.zeros((self.n, self.n))
        elif i < self.n:
            d = squared_distances(np.asarray(self.buffer), x)[:, 0]
            self._distances[i, :i] = self._distances[:i, i] = d
        self.buffer.append(x)

    def _make_regime(self, X, distances=None, build=True):
        """A regime with representative X. gamma, K and mu_K are set at once; G = W is built by
        Schur updates: all of them now if ``build``, otherwise step by step during the
        learning region (``_schur_steps``), and 'W' stays None until G is complete."""
        X = np.asarray(X, dtype=float)
        n = len(X)
        if distances is None:
            distances = np.zeros((n, n))
            for i in range(1, n):
                distances[i, :i] = distances[:i, i] = squared_distances(X[:i], X[i])[:, 0]
        gamma = median_gamma(distances, self.bandwidth_factor, FALLBACK_GAMMA)
        K = np.exp(-gamma * distances)
        regime = {'X': X, 'W': None, 'mu_K': np.mean(K, axis=1),
                  'gamma': gamma, 'nu': None, 'phi': None, 'eta': None, 'nu_initial': None,
                  'score_mean': None, 'score_sd': None, 'created': self.t, 'calibrated_at': None,
                  'schur_min_delta': np.inf,
                  '_schur': dict(K=K, G=np.zeros((n, n)), r=0, n_lambda=n * self.reg_lambda)}
        if build:
            self._schur_steps(regime, n)
        return regime

    def _schur_steps(self, regime, count):
        """Up to `count` Schur updates of a regime's G; set 'W' when G is complete."""
        st = regime.get('_schur')
        if st is None:
            return
        n = len(st['K'])
        for _ in range(min(count, n - st['r'])):
            delta = schur_append(st['G'], st['r'], st['K'], st['n_lambda'])
            regime['schur_min_delta'] = min(regime['schur_min_delta'], delta)
            st['r'] += 1
        if st['r'] == n:
            regime['W'] = st['G']
            del regime['_schur']             # K is no longer needed

    # -- thresholds --------------------------------------------------------------
    def eta_at(self, regime_id, t):
        """Detection threshold of a regime at step t >= 1 after a resume."""
        regime = self.regimes[regime_id]
        alpha = self.alpha_ep * self.t_star / ((t + self.t_star) * (t + self.t_star + 1))
        return regime['score_mean'] + exp_k(alpha) * regime['score_sd']

    # -- logging -----------------------------------------------------------------
    def _say(self, message):
        if self.verbose:
            print(message)

    def regime_summary(self):
        """Per-regime thresholds, subset statistics, creation time and adjustments."""
        return [dict(regime=i, created=r['created'], calibrated_at=r['calibrated_at'],
                     gamma=r['gamma'], nu_initial=r['nu_initial'], nu=r['nu'], phi=r['phi'],
                     eta=r['eta'], score_mean=r['score_mean'], score_sd=r['score_sd'],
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
        self._recent = deque(maxlen=self.k_conf)
        self._consec = 0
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
            self.regimes.append(self._make_regime(B, self._distances, build=False))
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
        self._detector = SlidingWindowScorer(self._kernel, regime, self.reg_lambda, self.m)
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
        refs, keys = ([regime], [('own', x)]) if is_new else ([], [])
        for k in cross:
            refs.append(self.regimes[k])
            keys.append(('cross', k))
        scorer = OnlineSubsetScorer(self._kernel, refs, self.reg_lambda,
                                    self.draw_subsets(x, visit, self.L), self.L, self.online_scheme,
                                    deferred=(0,) if is_new else ())
        region = dict(regime=x, is_new=is_new, cross=cross, count=0, visit=visit,
                      parallel=not is_new, online=scorer, keys=keys,
                      log=dict(regime=x, kind=kind, start=self.t + 1, end=None,
                               planned_end=self.t + self.L, cross_tested=list(cross),
                               completed=False, paused=bool(is_new), aborted=False,
                               online_scheme=scorer.scheme))
        self._region = region
        self.region_log.append(region['log'])
        if is_new:
            self.state = 'LEARN'
            self._say(f'  -> learning region [{self.t + 1}, {self.t + self.L}] for regime {x}: '
                      f'{kind}' + (f' (cross-test vs {cross})' if cross else ''))
        else:
            self._resume()             # detection runs during the cross-test region
            self._say(f'  -> resume detection on regime {x}; parallel cross-test vs {cross} '
                      f'over [{self.t + 1}, {self.t + self.L}]')

    # -- learning region ---------------------------------------------------------
    def _push_region(self, z):
        """One region point. For a new regime, with h = floor(L/2): arrivals 1..h each make up
        to ceil(n/h) Schur updates of its G (its own scores wait); arrivals h+1..L each process
        up to two waiting points against it. Older regimes are scored from arrival 1."""
        region = self._region
        region['online'].push(z)
        region['count'] += 1
        if region['is_new']:
            h = max(1, self.L // 2)
            if region['count'] <= h:
                self._schur_steps(self.regimes[region['regime']], -(-self.n // h))
            else:
                region['online'].advance(0, 2)
        if region['count'] == self.L:
            self._finish_region()

    def _feed_region(self, z):
        """New-regime region (detection paused); its points count toward the detection window."""
        self._detector.push(z)
        self._push_region(z)

    def draw_subsets(self, regime_index, visit, L=None):
        L = self.L if L is None else L
        rng = np.random.default_rng([self.seed, int(regime_index), int(visit)])
        return np.stack([rng.choice(L, size=self.m, replace=False) for _ in range(self.n_subsets)])

    def _finish_region(self):
        region, x = self._region, self._region['regime']
        if region['is_new']:                 # no-op on the schedule above; kept as a guard
            self._schur_steps(self.regimes[x], self.n)
            region['online'].advance(0, region['online'].pending(0))
        scores = region['online'].scores()
        self.calibrate_from_scores(x, dict(zip(region['keys'], scores)), region['cross'],
                                   own=region['is_new'])
        region['log'].update(end=self.t, completed=True)
        self._region = None
        if not region['parallel']:
            self._resume()

    def calibrate_from_scores(self, x, scores, cross, own=True):
        """Thresholds of regime x (if own) and the cross caps/flags, from the subset scores.

        scores: {('own', x): own scores, ('cross', k): scores against R_k}.
        """
        regime = self.regimes[x]
        if own:
            own_scores = scores[('own', x)]
            s_mean, s_sd = float(np.mean(own_scores)), float(np.std(own_scores, ddof=1))
            regime.update(score_mean=s_mean, score_sd=s_sd, L_used=self.L, subsets=self.n_subsets)
            regime['nu'] = self.shrink * (s_mean + exp_k(self.alpha_nu) * s_sd)
            regime['phi'] = self.shrink * (s_mean + exp_k(self.alpha_phi) * s_sd)
            regime['nu_initial'] = regime['nu']
            regime['eta'] = self.eta_at(x, 1)                      # t = 1 (det flags)
            regime['calibrated_at'] = self.t
            self.calibration_log.append(dict(
                time=self.t, regime=x, reference=x, kind='null', L_used=self.L,
                subsets=self.n_subsets, mean=s_mean, sd=s_sd, nu=regime['nu'],
                phi=regime['phi'], eta1=regime['eta']))
            self._say(f'  [t={self.t}] regime {x} calibrated: nu={regime["nu"]:.4g}, '
                      f'phi={regime["phi"]:.4g}, eta(1)={regime["eta"]:.5g}')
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
        """An alarm during a recall region drops its cross tests (pairs stay untested)."""
        region = self._region
        region['log'].update(end=self.t, completed=False, aborted=True, aborted_at=self.t)
        self.abort_log.append(dict(time=self.t, regime=region['regime'],
                                   pairs=list(region['cross']), points=region['count']))
        self._say(f'  [t={self.t}] parallel cross-test of regime {region["regime"]} aborted '
                  f'after {region["count"]} points; pairs {region["cross"]} stay untested')
        self._region = None

    # -- detection ---------------------------------------------------------------
    def _alarm_now(self, regime):
        self.global_changepoints.append(self.t)
        self.alarm_log.append(dict(
            time=self.t, regime=regime, steps_since_resume=self._steps,
            scores=[v for v, _ in self._recent], thresholds=[h for _, h in self._recent]))
        self.buffer = []
        self._detector = None
        self.state = 'COLLECT_B'

    def _detect(self):
        """One detection step. Returns (score, eta, confirmed alarm)."""
        if self._detector.ready:
            self._steps += 1
        if self._steps == 0:
            return np.nan, np.nan, False
        score = self._detector.score()
        threshold = self.eta_at(self.active_regime_id, self._steps)
        self._consec = self._consec + 1 if score > threshold else 0
        self._recent.append((float(score), float(threshold)))
        return score, threshold, self._consec >= self.k_conf

    # -- streaming ---------------------------------------------------------------
    def update(self, x):
        """Process one observation; return the detection score (NaN if none)."""
        self.t += 1
        x = np.atleast_1d(np.asarray(x, dtype=float))
        score, threshold = np.nan, np.nan

        if self.state == 'INIT_REGIME':
            self._buffer_append(x)
            self.regime_log.append(-1)
            if len(self.buffer) == self.n:
                B = np.asarray(self.buffer)
                self.regimes.append(self._make_regime(B, self._distances, build=False))
                self.recognition_log.append(dict(
                    time=self.t, regime=0, is_new=True, alarm_time=None, batch_start=0,
                    batch_end=self.t, gamma=self.regimes[0]['gamma'], scores=[], accepted=[]))
                self.buffer, self._distances = [], None
                self._start_regime(0, True)

        elif self.state == 'COLLECT_B':
            self._buffer_append(x)
            self.regime_log.append(-1)
            if len(self.buffer) == self.n:
                self._say(f'\n  [Recognition @ t={self.t}]')
                self._recognize()
                self.buffer, self._distances = [], None

        elif self.state == 'LEARN':
            self.regime_log.append(self.active_regime_id)
            self._feed_region(x)

        elif self.state == 'ACTIVE':
            self.regime_log.append(self.active_regime_id)
            self._detector.push(x)
            score, threshold, fired = self._detect()
            if fired:
                regime = self.active_regime_id
                self._say(f'\nTime {self.t}: *** CHANGE CONFIRMED *** (regime {regime})')
                self._alarm_now(regime)
                if self._region is not None:
                    self._abort_parallel()
            if self.state == 'ACTIVE' and self._region is not None:
                self._push_region(x)

        self.pearson_div_scores.append(score)
        self.threshold_log.append(threshold)
        return score
