"""Operator score matching with matrix-product operators instead of dense window matrices.

Same loss as :mod:`osm` (Taylor or any fixed polynomial score of depth ``d``, same light-cone
windows, same restriction of ``H_theta`` to the terms inside each window), so for every direction
the value agrees with :class:`osm.Direction` up to the MPO truncation error. What changes is the
representation:

* ``H_theta`` on the window is an MPO built from a finite-state automaton over the variational
  strings (bond ``2 + #prefixes``: 5 for 2-local, 17 for 3-local); its tensors are linear in theta;
* the score ``D = sum_l c_l ad_H^l F`` is built by Horner's rule,
  ``T_d = c_d F, T_l = c_l F + [H, T_{l+1}], D = c_0 F + [H, T_1]``, compressing each commutator
  by SVD (discarded weight <= ``rtol**2`` of the squared Frobenius norm, per bond);
* ``rho_W`` is a fixed MPO, and the loss ``tr(rho D^dag D) - 2 Re tr((rho F - F rho) D)`` is a
  three-layer (resp. two-layer) transfer-matrix contraction.

The cost is polynomial in the operator bond dimension of ``D`` instead of ``4**W``.

**Gradient.** Reverse-mode autodiff (PyTorch) through the whole construction, including the
truncated SVDs. The SVD backward is the standard one (as in ``torch.linalg.svd``) extended to a
truncated factorisation (both projector terms, discarded singular values treated as zero) and with
a Lorentzian-broadened ``1 / (s_k**2 - s_j**2)`` so that degenerate singular values (symmetric
windows) give no NaNs; the loss is gauge invariant, so the broadening only removes 0/0 terms.

The gradient is that of the fixed-rank map, so it is exact only where the operator ranks are
locally constant (generic theta). At structured points (theta = 0, theta exactly the truth, any
theta with an exactly vanishing coefficient pattern that lowers a bond rank) it misses the
rank-raising directions and can be wrong or NaN; within ~rtol of such a point likewise.
:meth:`MPOOSM.solve` therefore offsets the start by ``jitter`` (default 1e-6) random noise; the
L-BFGS iterates are then generic.

Use ``OMP_NUM_THREADS=1`` with ``procs > 1`` (fork pool after a multithreaded OpenMP region can hang).
"""
from __future__ import annotations

import math

import numpy as np
import torch

from .expectations import reduced_density_matrix
from .osm import OSM, _psd_project, _span, light_cone

CDT = torch.complex128
_SIG = torch.tensor(np.array([np.eye(2), [[0, 1], [1, 0]], [[0, -1j], [1j, 0]], [[1, 0], [0, -1]]]),
                    dtype=CDT)


# ------------------------------------------------------------------ truncated SVD with a safe backward
def _svd(A):
    """Reduced SVD; falls back to LAPACK gesvd (slower, always converges) when torch's gesdd fails."""
    try:
        return torch.linalg.svd(A, full_matrices=False)
    except torch.linalg.LinAlgError:
        import scipy.linalg
        U, S, Vh = scipy.linalg.svd(A.detach().numpy(), full_matrices=False, lapack_driver="gesvd")
        return torch.from_numpy(U), torch.from_numpy(S), torch.from_numpy(Vh)


class _TSVD(torch.autograd.Function):
    """``A ~ U diag(S) Vh`` keeping the smallest ``k`` with discarded weight <= rtol**2 * |A|_F**2
    (never splitting a near-degenerate multiplet)."""

    @staticmethod
    def forward(ctx, A, rtol: float):
        U, S, Vh = _svd(A)
        s2 = S * S
        tot = float(s2.sum())
        if tot == 0.0:
            k = 1
        else:
            tail = torch.flip(torch.cumsum(torch.flip(s2, [0]), 0), [0])  # tail[k] = sum_{j>=k}
            k = max(1, int((tail > rtol * rtol * tot).sum()))
            while k < len(S) and float(S[k]) > float(S[k - 1]) * (1 - 1e-7):
                k += 1
        U, S, Vh = U[:, :k].contiguous(), S[:k].contiguous(), Vh[:k].contiguous()
        ctx.save_for_backward(U, S, Vh)
        return U, S, Vh

    @staticmethod
    def backward(ctx, gU, gS, gVh):
        U, S, Vh = ctx.saved_tensors
        V, gV = Vh.mH, gVh.mH
        Sc = S.to(CDT)
        UhgU = U.mH @ gU
        VhgV = V.mH @ gV
        skU = UhgU - UhgU.mH
        skV = VhgV - VhgV.mH
        # (a s_k + b s_j) / (s_k^2 - s_j^2) = (a+b)/2 / (s_k - s_j) + (a-b)/2 / (s_k + s_j)
        # (a = skU[j,k], b = skV[j,k]). Gauge invariance makes a+b vanish on degenerate pairs,
        # so only the first denominator is broadened; the second is finite and kept exactly.
        Dm = S[None, :] - S[:, None]
        Sp = S[None, :] + S[:, None]
        eta = 1e-10 * Sp
        Fm = (Dm / (Dm * Dm + eta * eta)).to(CDT)
        Fp = (1.0 / Sp).to(CDT)
        inner = 0.5 * (skU + skV) * Fm + 0.5 * (skU - skV) * Fp
        inner.fill_diagonal_(0)
        inner = inner + torch.diag(gS.to(CDT) + torch.diagonal(skU) / (2 * Sc))
        gA = U @ inner @ Vh
        gUS = gU / Sc[None, :]
        gA = gA + (gUS - U @ (U.mH @ gUS)) @ Vh
        SgV = gV.mH / Sc[:, None]
        gA = gA + U @ (SgV - (SgV @ V) @ Vh)
        return gA, None


def _tsvd(A, rtol):
    return _TSVD.apply(A, rtol)


# ------------------------------------------------------------------ MPO algebra (tensors (Dl, out, in, Dr))
def mpo_mul(A, B):
    """Operator product ``A @ B``."""
    out = []
    for a, b in zip(A, B):
        w = torch.einsum("aijb,cjkd->acikbd", a, b)
        s = w.shape
        out.append(w.reshape(s[0] * s[1], 2, 2, s[4] * s[5]))
    return out


def mpo_add(A, B, cb=1.0):
    """``A + cb * B``."""
    n = len(A)
    if n == 1:
        return [A[0] + cb * B[0]]
    out = []
    for i, (a, b) in enumerate(zip(A, B)):
        if i == 0:
            out.append(torch.cat([a, cb * b], dim=3))
        elif i == n - 1:
            out.append(torch.cat([a, b], dim=0))
        else:
            z1 = a.new_zeros((a.shape[0], 2, 2, b.shape[3]))
            z2 = a.new_zeros((b.shape[0], 2, 2, a.shape[3]))
            out.append(torch.cat([torch.cat([a, z1], 3), torch.cat([z2, b], 3)], 0))
    return out


def mpo_compress(A, rtol: float, rtol_left: float = 1e-15):
    """Left sweep (SVD, only numerically-zero values dropped), then right sweep truncating at ``rtol``.
    Returns a right-canonical MPO (all weight on site 0)."""
    A = list(A)
    n = len(A)
    for i in range(n - 1):
        Dl, _, _, Dr = A[i].shape
        U, S, Vh = _tsvd(A[i].reshape(Dl * 4, Dr), rtol_left)
        A[i] = U.reshape(Dl, 2, 2, -1)
        A[i + 1] = torch.einsum("ab,bijc->aijc", S.to(CDT)[:, None] * Vh, A[i + 1])
    for i in range(n - 1, 0, -1):
        Dl, _, _, Dr = A[i].shape
        U, S, Vh = _tsvd(A[i].reshape(Dl, 4 * Dr), rtol)
        A[i] = Vh.reshape(-1, 2, 2, Dr)
        A[i - 1] = torch.einsum("aijb,bc->aijc", A[i - 1], U * S.to(CDT)[None, :])
    return A


def mpo_commutator(H, B, rtol):
    return mpo_compress(mpo_add(mpo_mul(H, B), mpo_mul(B, H), -1.0), rtol)


def product_mpo(digs):
    return [_SIG[a].reshape(1, 2, 2, 1).clone() for a in digs]


def mpo_dense(A) -> np.ndarray:
    """Dense matrix (site 0 most significant); for tests only."""
    M = A[0].detach()
    for w in A[1:]:
        M = torch.einsum("xijb,bklc->xikjlc", M, w.detach())
        s = M.shape
        M = M.reshape(s[0], s[1] * s[2], s[3] * s[4], s[5])
    return M[0, :, :, 0].numpy()


def dense_to_mpo(rho: np.ndarray, W: int, rtol: float = 1e-13):
    """MPO of a dense ``2**W`` operator by sequential SVD."""
    T = torch.tensor(np.asarray(rho), dtype=CDT).reshape([2] * (2 * W))
    T = T.permute([x for s in range(W) for x in (s, W + s)]).reshape(1, -1)
    out = []
    for s in range(W - 1):
        Dl = T.shape[0]
        M = T.reshape(Dl * 4, -1)
        U, S, Vh = _svd(M)
        s2 = S * S
        tail = torch.flip(torch.cumsum(torch.flip(s2, [0]), 0), [0])
        k = max(1, int((tail > rtol * rtol * s2.sum()).sum()))
        out.append(U[:, :k].reshape(Dl, 2, 2, k))
        T = S[:k].to(CDT)[:, None] * Vh[:k]
    out.append(T.reshape(T.shape[0], 2, 2, 1))
    return out


def partial_trace_window(rho: np.ndarray, n: int, lo: int, W: int) -> np.ndarray:
    """Reduced density matrix of a dense ``2**n`` state on sites ``lo .. lo+W-1`` (site 0 most
    significant), by direct partial trace (no Pauli tables)."""
    r = np.asarray(rho).reshape(2 ** lo, 2 ** W, 2 ** (n - lo - W), 2 ** lo, 2 ** W, 2 ** (n - lo - W))
    return np.einsum("aibajb->ij", r)


def dense_window_mpos(rho: np.ndarray, n: int, rtol: float = 1e-13):
    """``rho_mpo`` callback for :class:`MPOOSM` from a dense exact state."""
    return lambda lo, hi: dense_to_mpo(partial_trace_window(rho, n, lo, hi - lo + 1), hi - lo + 1, rtol)


# ------------------------------------------------------------------ H_theta as an automaton MPO
class HamiltonianMPO:
    """``H = sum_i theta_i P_i`` over strings ``P_i`` (digits on ``W`` sites, contiguous support of
    length <= k) as an MPO whose tensors are affine in theta. States: 0 = not started,
    1 = done, then one state per proper prefix of a string (from its first non-identity site)."""

    def __init__(self, strings: np.ndarray):
        strings = np.asarray(strings)
        self.W = W = strings.shape[1]
        prefixes: dict[tuple, int] = {}
        const = [set() for _ in range(W)]
        coef = [[] for _ in range(W)]  # (i, p_in, p_out, a)
        for i, dg in enumerate(strings):
            x, y = _span(dg)
            a = tuple(int(v) for v in dg[x:y + 1])
            prev = 0
            for j in range(len(a) - 1):
                key = a[:j + 1]
                if key not in prefixes:
                    prefixes[key] = 2 + len(prefixes)
                const[x + j].add((prev, prefixes[key], a[j]))
                prev = prefixes[key]
            coef[y].append((i, prev, 1, a[-1]))
        self.D = D = 2 + len(prefixes)
        self.W0, self.E, self.ie = [], [], []
        for s in range(W):
            w = torch.zeros((D, 2, 2, D), dtype=CDT)
            w[0, :, :, 0] = _SIG[0]
            w[1, :, :, 1] = _SIG[0]
            for p, q, a in const[s]:
                w[p, :, :, q] += _SIG[a]
            E = torch.zeros((len(coef[s]), D, 2, 2, D), dtype=CDT)
            for e, (i, p, q, a) in enumerate(coef[s]):
                E[e, p, :, :, q] = _SIG[a]
            self.W0.append(w)
            self.E.append(E)
            self.ie.append(torch.tensor([c[0] for c in coef[s]], dtype=torch.long))

    def __call__(self, th: torch.Tensor):
        thc = th.to(CDT)
        out = []
        for s in range(self.W):
            w = self.W0[s]
            if len(self.ie[s]):
                w = w + torch.einsum("e,eabcd->abcd", thc[self.ie[s]], self.E[s])
            if s == 0:
                w = w[0:1]
            if s == self.W - 1:
                w = w[..., 1:2]
            out.append(w)
        return out


# ------------------------------------------------------------------ contractions with rho
def trace_rho_DdagD(R, D):
    """``tr(rho D^dag D)``; ``R`` has ``R[s][a, o, i, b] = rho`` tensors (out = o, in = i)."""
    E = torch.ones((1, 1, 1), dtype=CDT)
    for r, m in zip(R, D):
        # E'[b, X, Y] = E[a, x, y] r[a, s, t, b] m[x, u, s, X] conj(m[y, u, t, Y])
        T = torch.einsum("axy,astb->xystb", E, r)
        T = torch.einsum("xystb,xusX->ytubX", T, m)
        E = torch.einsum("ytubX,yutY->bXY", T, m.conj())
    return E.reshape(())


def trace_GD(G, D):
    """``tr(G D)``."""
    E = torch.ones((1, 1), dtype=CDT)
    for g, m in zip(G, D):
        E = torch.einsum("ax,astb,xtsy->by", E, g, m)
    return E.reshape(())


# ------------------------------------------------------------------ one direction
class MPODirection:
    """Loss and gradient of one direction ``F = sigma^a_m`` on its window, with MPOs.
    Interface as :class:`osm.Direction` (``idx``, ``W``, ``loss_grad``)."""

    def __init__(self, R, lo: int, hi: int, m: int, a: int, V, d: int, coeffs=None,
                 rtol: float = 1e-10):
        self.lo, self.W, self.d, self.rtol = lo, hi - lo + 1, d, rtol
        spans = [_span(t) for t in V]
        self.idx = np.array([i for i, (s0, s1) in enumerate(spans) if s0 >= lo and s1 <= hi])
        self.H = HamiltonianMPO(np.asarray(V)[self.idx][:, lo:hi + 1])
        fd = np.zeros(self.W, np.int64)
        fd[m - lo] = a
        self.F = product_mpo(fd)
        self.R = [r.detach() for r in R]
        # G = rho F - F rho differs from rho only on site m
        j = m - lo
        self.G = list(self.R)
        r = self.R[j]
        self.G[j] = torch.einsum("aotb,ti->aoib", r, _SIG[a]) - torch.einsum("ot,atib->aoib", _SIG[a], r)
        self.c = (list(map(float, coeffs)) if coeffs is not None
                  else [0.0] + [(-1) ** (l + 1) / math.factorial(l) for l in range(1, d + 1)])
        if len(self.c) != d + 1:
            raise ValueError("need d + 1 coefficients")
        self.max_bond = 0

    def score(self, th_local: torch.Tensor):
        H = self.H(th_local)
        F, c = self.F, self.c
        T = [f * c[self.d] if s == 0 else f for s, f in enumerate(F)]
        for l in range(self.d - 1, 0, -1):
            T = mpo_add(mpo_commutator(H, T, self.rtol), F, c[l])
        D = mpo_commutator(H, T, self.rtol)
        if c[0] != 0.0:
            D = mpo_add(D, F, c[0])
        self.max_bond = max(w.shape[3] for w in D)
        return D

    def loss(self, th_local: torch.Tensor):
        D = self.score(th_local)
        return trace_rho_DdagD(self.R, D).real - 2 * trace_GD(self.G, D).real

    def loss_grad(self, th, need_grad: bool = True):
        t = torch.tensor(np.asarray(th)[self.idx], dtype=torch.float64, requires_grad=need_grad)
        if not need_grad:
            with torch.no_grad():
                return self.loss(t).item(), None
        L = self.loss(t)
        L.backward()
        return L.item(), t.grad.numpy().copy()


class MPOOSM(OSM):
    """:class:`osm.OSM` with :class:`MPODirection` directions. ``rho_mpo(lo, hi)`` (optional)
    supplies the window density matrix as an MPO; by default it is built from the dense window
    matrix of ``source`` (``reduced_density_matrix``), compressed at ``rho_rtol``."""

    def __init__(self, source, V, d: int, dirs=(1, 3), psd_project: bool = True, coeffs=None,
                 rtol: float = 1e-10, rho_rtol: float = 1e-13, rho_mpo=None):
        self.V, self.d, self.nV, self.n = np.asarray(V), d, len(V), source.n
        cache: dict[tuple[int, int], list] = {}
        raw_min: list[float] = []
        self.dirs = []
        for m in range(self.n):
            lo, hi = light_cone(self.V, m, d)
            if (lo, hi) not in cache:
                if rho_mpo is not None:
                    cache[(lo, hi)] = rho_mpo(lo, hi)
                else:
                    r = reduced_density_matrix(source, lo, hi - lo + 1)
                    raw_min.append(float(np.linalg.eigvalsh(r)[0]))
                    if psd_project and raw_min[-1] < 0:
                        r = _psd_project(r)
                    cache[(lo, hi)] = dense_to_mpo(r, hi - lo + 1, rho_rtol)
            for a in dirs:
                self.dirs.append(MPODirection(cache[(lo, hi)], lo, hi, m, a, self.V, d, coeffs, rtol))
        self.Wmax = max(D.W for D in self.dirs)
        self.min_rdm_eig = min(raw_min) if raw_min else float("nan")
        self.nevals = 0
        self._pool = None

    def solve(self, th0=None, jitter: float = 1e-6, seed: int = 0, **kw):
        """:meth:`OSM.solve` from ``th0 + jitter * N(0, 1)`` (see the module notes on the gradient)."""
        th0 = np.zeros(self.nV) if th0 is None else np.asarray(th0, float)
        th0 = th0 + jitter * np.random.default_rng(seed).normal(size=self.nV)
        return super().solve(th0, **kw)
