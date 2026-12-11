"""Operator score matching (Shukla, Jayakumar, Lokhov, arXiv:2609.25246), minimised with L-BFGS.

* model:      ``H_theta = sum_i theta_i h_i`` (temperature absorbed: the target is ``beta * H``)
* directions: ``F in {X_m, Z_m}``, single-site Paulis
* score:      ``D^(d) H = sum_{l=1}^d (-1)**(l+1) / l! ad_H^l F`` (paper Eq. 12, Taylor truncation)
* loss:       ``L(theta) = sum_F <(D H)^dag (D H)> - 2 Re <[F, D H]>`` (paper Eq. 8, integration
  by parts, so the true score is never needed)

Each direction only involves operators in the depth-``d`` light cone of ``F``, so its terms are
evaluated with the reduced density matrix on that window. The window matrices are rebuilt from
Pauli expectation values (:func:`reduced_density_matrix`), so OSM reads exactly the same dataset
as the SDP: an ``ExactExpectations`` or a ``SampledExpectations`` source. With sampled data the
window matrices need not be positive semidefinite, and the loss can then be unbounded below.

The gradient is exact (reverse mode through ``ad_H``); ``H`` and ``F`` are applied through their
Pauli structure (one flip mask per group of terms), so a commutator costs O(#masks * 4**W).
"""
from __future__ import annotations

import math
import multiprocessing as mp
import time

import numpy as np
import scipy.optimize as so

from .expectations import reduced_density_matrix

_SIG = np.array([np.eye(2), [[0, 1], [1, 0]], [[0, -1j], [1j, 0]], [[1, 0], [0, -1]]], complex)


def _span(dig):
    nz = np.nonzero(dig)[0]
    return int(nz[0]), int(nz[-1])


def pauli_columns(dig_w) -> tuple[int, np.ndarray]:
    """For a string on W sites (site 0 most significant): flip mask ``x`` and ``v[b] = P[b ^ x, b]``."""
    W = len(dig_w)
    x, v = 0, np.ones(1, complex)
    for s, a in enumerate(dig_w):
        fx = 1 if a in (1, 2) else 0
        x |= fx << (W - 1 - s)
        v = np.kron(v, np.array([_SIG[a][0 ^ fx, 0], _SIG[a][1 ^ fx, 1]]))
    return x, v


def light_cone(V, m: int, d: int) -> tuple[int, int]:
    """Sites ``[lo, hi]`` reached from site ``m`` by ``d`` commutators with the terms of ``V``."""
    lo = hi = m
    spans = [_span(t) for t in V]
    for _ in range(d):
        nlo, nhi = lo, hi
        for s0, s1 in spans:
            if s1 >= lo and s0 <= hi:
                nlo, nhi = min(nlo, s0), max(nhi, s1)
        lo, hi = nlo, nhi
    return lo, hi


class Direction:
    """Loss and exact gradient of one direction ``F = sigma^a_m`` on its light-cone window."""

    def __init__(self, rho_w: np.ndarray, lo: int, hi: int, m: int, a: int, V, d: int, coeffs=None):
        self.lo, self.W, self.d = lo, hi - lo + 1, d
        N = 2 ** self.W
        self.rho = rho_w
        spans = [_span(t) for t in V]
        self.idx = np.array([i for i, (s0, s1) in enumerate(spans) if s0 >= lo and s1 <= hi])
        groups: dict[int, list] = {}
        for j, i in enumerate(self.idx):
            x, v = pauli_columns(V[i][lo:hi + 1])
            groups.setdefault(x, []).append((j, v))
        self.masks = list(groups)
        self.mask_j = [np.array([j for j, _ in groups[x]]) for x in self.masks]
        self.mask_v = [np.array([v for _, v in groups[x]]) for x in self.masks]
        fd = np.zeros(self.W, np.int64)
        fd[m - lo] = a
        self.fx, self.fv = pauli_columns(fd)
        self.ar = np.arange(N)
        self.perm = {x: self.ar ^ x for x in self.masks + [self.fx]}
        # D = sum_{l=0}^d c_l ad_H^l F; default: Taylor coefficients of 1 - exp(-x) (c_0 = 0)
        self.c = (list(map(float, coeffs)) if coeffs is not None
                  else [0.0] + [(-1) ** (l + 1) / math.factorial(l) for l in range(1, d + 1)])
        if len(self.c) != d + 1:
            raise ValueError("need d + 1 coefficients")

    def _hx(self, th):
        t = th[self.idx]
        return [t[js] @ vs for js, vs in zip(self.mask_j, self.mask_v)]

    def _comm(self, hx, B):
        """``[H, B]`` with ``H[b ^ x, b] = h_x[b]``."""
        out = np.zeros_like(B)
        for x, h in zip(self.masks, hx):
            p = self.perm[x]
            out += h[p][:, None] * B[p, :]
            out -= B[:, p] * h[None, :]
        return out

    def _Fleft(self, B):
        p = self.perm[self.fx]
        return self.fv[p][:, None] * B[p, :]

    def _Fright(self, B):
        p = self.perm[self.fx]
        return B[:, p] * self.fv[None, :]

    def loss_grad(self, th, need_grad: bool = True):
        """Loss of this direction and its gradient restricted to ``self.idx``."""
        hx, rho, d, c = self._hx(th), self.rho, self.d, self.c
        N = 2 ** self.W
        F = np.zeros((N, N), complex)
        F[self.perm[self.fx], self.ar] = self.fv
        B, D = [F], c[0] * F
        for l in range(1, d + 1):
            Bl = self._comm(hx, B[-1])
            D += c[l] * Bl
            if l < d:
                B.append(Bl)
        Dr = D @ rho
        L = np.real(np.vdot(D, Dr)) - 2 * np.real(np.sum(rho.T * (self._Fleft(D) - self._Fright(D))))
        if not need_grad:
            return L, None
        Y = Dr - (self._Fleft(rho) - self._Fright(rho))
        mvec = [np.zeros(N, complex) for _ in self.masks]
        A = c[d] * Y
        for l in range(d, 0, -1):
            if l < d:
                A = c[l] * Y + self._comm(hx, A)
            P, Ac = B[l - 1], A.conj()
            for k, x in enumerate(self.masks):
                p = self.perm[x]
                mvec[k] += np.sum(P * Ac[p, :], axis=1) - np.sum(Ac * P[:, p], axis=0)
        g = np.zeros(len(self.idx))
        for k, (js, vs) in enumerate(zip(self.mask_j, self.mask_v)):
            g[js] = 2 * np.real(vs @ mvec[k])
        return L, g


def _psd_project(r: np.ndarray) -> np.ndarray:
    w, U = np.linalg.eigh(0.5 * (r + r.conj().T))
    w = np.clip(w, 0, None)
    return (U * (w / w.sum())) @ U.conj().T


_WORKER: "OSM | None" = None


def _work(args):
    j, th = args
    return _WORKER.dirs[j].loss_grad(th)


class OSM:
    """Total OSM loss over all directions, built from an expectation-value source.

    ``V``: variational strings (shape ``(nV, n)``); ``d``: Taylor depth; ``dirs``: single-site
    Paulis used as directions (1 = X, 3 = Z). ``psd_project``: replace each window matrix by its
    projection onto density matrices (negative eigenvalues clipped, trace renormalised). Noisy
    windows can have negative eigenvalues, which make the loss unbounded below; for exact data this
    is a no-op. ``min_rdm_eig`` reports the smallest eigenvalue before projection.
    ``coeffs``: polynomial coefficients ``c_0..c_d`` of the score ``D = sum_l c_l ad_H^l F``
    (default: Taylor; see ``osm_cheb.py`` for a Chebyshev choice)."""

    def __init__(self, source, V, d: int, dirs=(1, 3), psd_project: bool = True, coeffs=None):
        self.V, self.d, self.nV, self.n = np.asarray(V), d, len(V), source.n
        rdm: dict[tuple[int, int], np.ndarray] = {}
        raw_min: list[float] = []
        self.dirs = []
        for m in range(self.n):
            lo, hi = light_cone(self.V, m, d)
            if (lo, hi) not in rdm:
                rdm[(lo, hi)] = reduced_density_matrix(source, lo, hi - lo + 1)
                raw_min.append(float(np.linalg.eigvalsh(rdm[(lo, hi)])[0]))
                if psd_project and raw_min[-1] < 0:
                    rdm[(lo, hi)] = _psd_project(rdm[(lo, hi)])
            for a in dirs:
                self.dirs.append(Direction(rdm[(lo, hi)], lo, hi, m, a, self.V, d, coeffs))
        self.Wmax = max(D.W for D in self.dirs)
        self.min_rdm_eig = min(raw_min)
        self.nevals = 0
        self._pool = None

    def loss_grad(self, th) -> tuple[float, np.ndarray]:
        self.nevals += 1
        if self._pool is not None:
            res = self._pool.map(_work, [(j, th) for j in range(len(self.dirs))], chunksize=1)
        else:
            res = [D.loss_grad(th) for D in self.dirs]
        L, g = 0.0, np.zeros(self.nV)
        for D, (l, gl) in zip(self.dirs, res):
            L += l
            g[D.idx] += gl
        return L, g

    def solve(self, th0=None, maxiter: int = 3000, procs: int = 1, gtol: float = 1e-11,
              ftol: float = 1e-16, maxcor: int = 50) -> tuple[np.ndarray, dict]:
        """Minimise with L-BFGS (scipy L-BFGS-B, no bounds) from ``th0`` (zeros by default).
        ``procs > 1`` evaluates directions in a fork pool; memory per worker ~ a few 4**Wmax
        complex matrices, so keep ``procs`` small for Wmax >= 11."""
        global _WORKER
        _WORKER = self
        th0 = np.zeros(self.nV) if th0 is None else np.asarray(th0, float)
        self._pool = mp.get_context("fork").Pool(procs) if procs > 1 else None
        t0 = time.time()
        try:
            r = so.minimize(self.loss_grad, th0, jac=True, method="L-BFGS-B",
                            options=dict(maxiter=maxiter, maxfun=2 * maxiter, ftol=ftol, gtol=gtol,
                                         maxcor=maxcor))
            L, g = self.loss_grad(r.x)
        finally:
            if self._pool is not None:
                self._pool.close()
                self._pool.join()
                self._pool = None
        return r.x, dict(loss=float(L), grad=float(np.abs(g).max()), iters=int(r.nit),
                         nevals=self.nevals, success=bool(r.success), message=str(r.message),
                         solve_time=time.time() - t0)
