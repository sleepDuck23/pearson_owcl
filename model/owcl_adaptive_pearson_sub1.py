"""v2-SUB1: v2-SUB with exactly one kernel per regime, used for everything.

Same model as ``SubAdaptivePearsonOWRCPD`` (v2-SUB) except:
1. Bandwidth: gamma_i = bandwidth_factor / (2 s_i), s_i = median squared pairwise distance
   in R_i (lower bound 1e-5, as in ``median_gamma``). One bandwidth_factor for all regimes
   (default 2.0); gamma_i is computed when the regime is created, then frozen.
2. That one kernel is used for detection, calibration, recognition (nu, phi) and the cap
   from other regimes. One inverse G per regime (no extra detection kernels).
3. One detection score and one threshold with the full alpha_ep:
   eta_i(t) = mean_i + (log(1/alpha_t) - 1) std_i, alpha_t = alpha_ep t0 / ((t + t0)(t + t0 + 1)).
4. The not-detectable flag uses this single threshold.
Everything else (S random m-subsets, nu, phi, the 5% cap, pair flags, Fix C, k_conf,
lambda, fixed references, online/batch calibration) is v2-SUB unchanged.

Every kernel evaluation is checked: its bandwidth must be the frozen gamma of a regime
(``KernelCheckError`` otherwise), and ``kernel_gammas_used`` records which were evaluated.
"""

from model.owcl_adaptive_pearson_sub import SubAdaptivePearsonOWRCPD


class KernelCheckError(AssertionError):
    """A kernel was evaluated with a bandwidth that is not a regime's single gamma."""


class SubOneKernelAdaptivePearsonOWRCPD(SubAdaptivePearsonOWRCPD):
    """v2-SUB1 (see the module docstring). ``bandwidth_factor`` replaces factor/det_factors."""

    def __init__(self, n, m, k_conf, L, bandwidth_factor=2.0, alpha_ep=1e-3, **kwargs):
        for key in ('factor', 'det_factors'):
            if key in kwargs:
                raise TypeError(f'v2-SUB1 takes bandwidth_factor, not {key}')
        super().__init__(n, m, k_conf, L, alpha_ep=alpha_ep, factor=float(bandwidth_factor),
                         det_factors=(float(bandwidth_factor),), **kwargs)
        self.bandwidth_factor = float(bandwidth_factor)
        self._regime_gammas = set()
        self.kernel_gammas_used = set()

    def _make_regime(self, X):
        regime = super()._make_regime(X)
        if regime['views']:
            raise KernelCheckError('v2-SUB1 regimes must have exactly one kernel')
        self._regime_gammas.add(regime['gamma'])
        return regime

    def _rbf_kernel(self, X, Y, gamma_override=None):
        gamma = self.gamma if gamma_override is None else gamma_override
        if gamma not in self._regime_gammas:
            raise KernelCheckError(f'kernel evaluated with gamma={gamma!r}, which is not a '
                                   f'regime bandwidth {sorted(self._regime_gammas)}')
        self.kernel_gammas_used.add(gamma)
        return super()._rbf_kernel(X, Y, gamma_override=gamma)
