"""OSM with a Chebyshev instead of a Taylor score.

The exact OSM score is ``D H = f(ad_H) F`` with ``f(x) = 1 - exp(-x)``; Taylor-OSM truncates the
power series of ``f`` at degree ``d``. Here ``f`` is replaced by its degree-``d`` Chebyshev
interpolant on ``[-a, a]`` (paper Eq. 11 with a Chebyshev ``q_d``). The score still uses ``d``
nested commutators, so the locality (window size, matched ``k = d + 1`` for 2-local terms) is the
same as Taylor-OSM at depth ``d``; only the coefficients change, and they are fixed during the fit.

``a`` should bound the spectrum of ``ad_H`` on the windows, i.e. the energy spread
``E_max - E_min`` of the window Hamiltonian. The true ``H`` is unknown, so ``interval_from``
estimates ``a`` from a rough parameter vector (e.g. the cheap d = 1 Taylor-OSM solution).

Use the *local* (d = 1 window) spread for every depth. The full spread of the depth-d window grows
with its size, and fitting ``exp(-x)`` over that range wastes the polynomial on huge values at the
negative end; on exact n = 12 TFIM data that made the error grow with d. With the local interval
Chebyshev beats Taylor at beta <= 1 (e.g. beta = 0.5: 0.056 / 0.16 / 0.031 vs Taylor
0.16 / 0.098 / 0.057 for d = 1 / 2 / 3) and is no better at beta >= 2.
"""
from __future__ import annotations

import numpy as np
from numpy.polynomial import Chebyshev, Polynomial

from .osm import OSM, light_cone, pauli_columns


def cheb_coeffs(d: int, a: float) -> np.ndarray:
    """Power-series coefficients ``c_0..c_d`` (in ``x``) of the degree-``d`` Chebyshev interpolant
    of ``1 - exp(-x)`` on ``[-a, a]``."""
    p = Chebyshev.interpolate(lambda x: 1 - np.exp(-x), d, domain=[-a, a])
    c = p.convert(kind=Polynomial, domain=[-a, a], window=[-a, a]).coef
    return np.pad(c, (0, d + 1 - len(c)))


def interval_from(theta, V, d: int, n: int) -> float:
    """Largest energy spread ``E_max - E_min`` of ``H_theta`` restricted to the depth-``d`` windows
    (terms fully inside each window), a bound for the spectrum of ``ad_H`` there."""
    V = np.asarray(V)
    nz = [np.nonzero(t)[0] for t in V]
    a = 0.0
    for lo, hi in {light_cone(V, m, d) for m in range(n)}:
        W = hi - lo + 1
        H = np.zeros((2 ** W, 2 ** W), complex)
        ar = np.arange(2 ** W)
        for i, s in enumerate(nz):
            if s[0] >= lo and s[-1] <= hi and theta[i] != 0:
                x, v = pauli_columns(V[i][lo:hi + 1])
                H[ar ^ x, ar] += theta[i] * v
        w = np.linalg.eigvalsh(H)
        a = max(a, float(w[-1] - w[0]))
    return a


class ChebOSM(OSM):
    """Operator score matching with the degree-``d`` Chebyshev score on ``[-a, a]``.
    Same interface as :class:`OSM` (``loss_grad``, ``solve``)."""

    def __init__(self, source, V, d: int, a: float, dirs=(1, 3), psd_project: bool = True):
        self.a = float(a)
        self.coeffs = cheb_coeffs(d, self.a)
        super().__init__(source, V, d, dirs=dirs, psd_project=psd_project, coeffs=self.coeffs)
