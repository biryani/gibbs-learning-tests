"""Operator score matching with the exact (untruncated) score on a local window.

For the direction ``F = sigma^a_m`` the score is

    D = F - exp(-H_W) F exp(H_W),        H_W = sum_{P_i inside window} theta_i P_i,

the full series ``sum_{l>=1} (-1)**(l+1) / l! ad_H^l F`` (no Taylor truncation), but with ``H``
restricted to the window ``[m - r, m + r]`` (clipped to the chain). The loss is the OSM loss of
:mod:`osm` evaluated with the window density matrix. With ``r >= n - 1`` every window is the whole
chain, the model score equals the true score at ``theta = truth`` and the minimiser is the truth
(full data, no bias). For smaller ``r`` the only approximation is the window cut, which for 1D
Gibbs states should decay with ``r`` (imaginary-time evolved local operators are quasi-local).

**Dense and eigendecomposition based**: ``H_W = U diag(lam) U^dag``, the score is
``U (exp(-lam_i + lam_j) * F~_ij) U^dag``, and the gradient is exact (Daleckii-Krein divided
differences). The factors ``exp(lam_j - lam_i)`` reach ``exp(spread of H_W)``, so roundoff in
``F~`` is amplified by up to that much: in double precision this needs
``spread(H_W) = beta * (E_max - E_min of the window)`` below ~25-30. ``spread_max`` reports it.
"""
from __future__ import annotations

import time

import numpy as np

from .expectations import reduced_density_matrix
from .osm import OSM, _psd_project, _span, pauli_columns


def _divided_exp(lam: np.ndarray, sign: float) -> np.ndarray:
    """``K[i, j] = (exp(s lam_i) - exp(s lam_j)) / (lam_i - lam_j)`` (``s exp(s lam_i)`` on ties), stably."""
    dl = lam[:, None] - lam[None, :]
    base = np.exp(sign * lam)[None, :]  # exp(s lam_j)
    small = np.abs(dl) < 1e-12
    safe = np.where(small, 1.0, dl)
    K = base * np.expm1(sign * safe) / safe
    return np.where(small, sign * base, K)


class WindowDirection:
    """Exact-score loss and gradient for ``F = sigma^a_m`` on ``[lo, hi]``."""

    def __init__(self, rho_w: np.ndarray, lo: int, hi: int, m: int, a: int, V):
        self.lo, self.hi, self.W = lo, hi, hi - lo + 1
        N = 2 ** self.W
        self.rho = rho_w
        spans = [_span(t) for t in V]
        self.idx = np.array([i for i, (s0, s1) in enumerate(spans) if s0 >= lo and s1 <= hi])
        self.cols = [pauli_columns(V[i][lo:hi + 1]) for i in self.idx]
        fd = np.zeros(self.W, np.int64)
        fd[m - lo] = a
        fx, fv = pauli_columns(fd)
        self.ar = np.arange(N)
        self.F = np.zeros((N, N), complex)
        self.F[self.ar ^ fx, self.ar] = fv
        self.spread = 0.0

    def hamiltonian(self, th) -> np.ndarray:
        N = 2 ** self.W
        H = np.zeros((N, N), complex)
        for (x, v), t in zip(self.cols, np.asarray(th)[self.idx]):
            H[self.ar ^ x, self.ar] += t * v
        return 0.5 * (H + H.conj().T)

    def loss_grad(self, th, need_grad: bool = True, eig=None):
        """Standalone evaluation (eigendecomposition of its own window)."""
        lam, U = eig if eig is not None else np.linalg.eigh(self.hamiltonian(th))
        rho_t = U.conj().T @ self.rho @ U
        L, Qt = self.eigen_terms(lam, U, rho_t, need_grad)
        if not need_grad:
            return L, None
        return L, self.grad_from(U @ Qt @ U.conj().T)

    def eigen_terms(self, lam, U, rho_t, need_grad: bool = True):
        """Loss and ``Q^T`` (eigenbasis) with ``dL = -2 Re tr(U Q^T U^dag dH)``. Everything in the
        eigenbasis of ``H_W``: ``F~ = U^dag F U``, ``D~ = F~ - E o F~``."""
        lam = lam - lam.mean()  # exp(-H) F exp(H) is shift invariant
        self.spread = float(lam[-1] - lam[0])
        Uh = U.conj().T
        Ft = Uh @ (self.F @ U)
        E = np.exp(lam[None, :] - lam[:, None])  # E[i, j] = exp(-lam_i + lam_j)
        Dt = Ft - E * Ft
        Dr = Dt @ rho_t
        Fr, rF = Ft @ rho_t, rho_t @ Ft
        # tr(rho [F, D]) = sum (rho F)^T o D - sum (F rho)^T o D
        L = np.real(np.vdot(Dt, Dr)) - 2 * np.real(np.sum((rF - Fr).T * Dt))
        if not need_grad:
            return float(L), None
        Yt = Dr - (Fr - rF)
        Yh = Yt.conj().T
        eL, eR = np.exp(-lam), np.exp(lam)
        Km, Kp = _divided_exp(lam, -1.0), _divided_exp(lam, 1.0)
        Q = Km * ((Ft * eR[None, :]) @ Yh).T + Kp * (Yh @ (eL[:, None] * Ft)).T
        return float(L), Q.T

    def grad_from(self, Z):
        """``dL/dtheta_k = -2 Re tr(Z P_k)`` with ``tr(Z P) = sum_b Z[b, b ^ x] v[b]``."""
        return np.array([-2 * np.real(np.sum(Z[self.ar, self.ar ^ x] * v)) for x, v in self.cols])


class WindowOSM(OSM):
    """OSM with the exact score on windows of radius ``r`` around each direction's site.
    Directions sharing a window share one eigendecomposition per evaluation."""

    def __init__(self, source, V, r: int, dirs=(1, 3), psd_project: bool = True, rho=None):
        self.V, self.r, self.nV, self.n = np.asarray(V), r, len(V), source.n
        self.d = None
        cache: dict[tuple[int, int], np.ndarray] = {}
        raw_min: list[float] = []
        self.dirs = []
        for m in range(self.n):
            lo, hi = max(0, m - r), min(self.n - 1, m + r)
            if (lo, hi) not in cache:
                if rho is not None:  # dense exact state: partial trace
                    from .osm_mpo import partial_trace_window
                    rw = partial_trace_window(rho, self.n, lo, hi - lo + 1)
                else:
                    rw = reduced_density_matrix(source, lo, hi - lo + 1)
                raw_min.append(float(np.linalg.eigvalsh(rw)[0]))
                if psd_project and raw_min[-1] < 0:
                    rw = _psd_project(rw)
                cache[(lo, hi)] = rw
            for a in dirs:
                self.dirs.append(WindowDirection(cache[(lo, hi)], lo, hi, m, a, self.V))
        self.Wmax = max(D.W for D in self.dirs)
        self.min_rdm_eig = min(raw_min)
        self.nevals = 0
        self._pool = None

    def loss_grad(self, th):
        """Directions sharing a window share the eigendecomposition, ``U^dag rho U`` and the
        back-transformation of the gradient (it is linear in the per-direction ``Q``)."""
        self.nevals += 1
        groups: dict[tuple[int, int], list] = {}
        for D in self.dirs:
            groups.setdefault((D.lo, D.hi), []).append(D)
        L, g = 0.0, np.zeros(self.nV)
        for ds in groups.values():
            lam, U = np.linalg.eigh(ds[0].hamiltonian(th))
            rho_t = U.conj().T @ ds[0].rho @ U
            Qsum = None
            for D in ds:
                l, Qt = D.eigen_terms(lam, U, rho_t)
                L += l
                Qsum = Qt if Qsum is None else Qsum + Qt
            g[ds[0].idx] += ds[0].grad_from(U @ Qsum @ U.conj().T)
        return L, g

    @property
    def spread_max(self) -> float:
        return max(D.spread for D in self.dirs)
