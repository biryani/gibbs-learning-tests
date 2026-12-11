"""Data of the matrix-EEB Hamiltonian-learning SDP (Artymowicz, arXiv:2403.18061).

Given an expectation-value source (exact or shot-noisy), builds everything the SDP needs:

* perturbing operators ``a_i``: all geometrically ``k``-local Pauli strings;
* variational terms ``h_alpha``: all geometrically ``kv``-local Pauli strings;
* ``G_ij = <a_i a_j> - <a_i><a_j>`` and ``D_ij = <a_j a_i> - <a_i><a_j> = conj(G_ij)``;
* ``H(h)_ij = <a_i [h, a_j]>_c``, linear in the coefficients ``h``;
* the Gram matrix of the stationarity map ``h -> H(h) - H(h)^dag``, whose (near-)null space
  contains the true Hamiltonian;
* the whitened ``log Delta`` and the whitened Hermitian parts of ``H(v)``.

Every correlator is a single Pauli expectation value read from the source, so one
``SampledExpectations`` object gives one consistent noisy dataset.
"""
from __future__ import annotations

import time

import numpy as np

from .paulis import IPOW, anticommutes, geometrically_local, multiply


class EEBData:
    def __init__(self, source, k: int, kv: int = 2, verbose: bool = False):
        t0 = time.time()
        self.source, self.n, self.k, self.kv = source, source.n, k, kv
        self.P = geometrically_local(self.n, k)
        self.V = geometrically_local(self.n, kv)
        r = self.r = len(self.P)
        self.m = source(self.P)
        G = np.empty((r, r), complex)
        for s in range(0, r, 256):
            dig, e = multiply(self.P[s:s + 256, None, :], self.P[None, :, :])
            G[s:s + 256] = IPOW[e] * source(dig)
        G -= np.outer(self.m, self.m)
        self.G = 0.5 * (G + G.conj().T)
        self.D = self.G.conj()
        # [h_alpha, a_j] = 2 h_alpha a_j when they anticommute, 0 otherwise
        al, jj = np.nonzero(anticommutes(self.V[:, None, :], self.P[None, :, :]))
        dig, e = multiply(self.V[al], self.P[jj])
        self.e_alpha, self.e_j, self.e_dig, self.e_ph = al, jj, dig, IPOW[e]
        if verbose:
            print(f"  EEBData n={self.n} k={k}: r={r}, {len(self.V)} variational terms, "
                  f"{len(al)} commutator terms ({time.time() - t0:.1f}s)", flush=True)

    # ---------------- H(h) ----------------
    def _K_cols(self, idx, rows=None):
        """``K[i, e] = <a_i P_e> - <a_i><P_e>`` with ``P_e = h_alpha a_j`` including its phase."""
        P = self.P if rows is None else self.P[rows]
        m = self.m if rows is None else self.m[rows]
        dig, e = multiply(P[:, None, :], self.e_dig[idx][None, :, :])
        K = IPOW[e] * self.source(dig)
        K -= np.outer(m, self.source(self.e_dig[idx]))
        return K * self.e_ph[idx][None, :]

    def H_of(self, Vmat, chunk: int = 1500) -> np.ndarray:
        """``H(v)_ij = <a_i [v, a_j]>_c`` for each row ``v`` of ``Vmat`` (coefficients on ``self.V``)."""
        Vmat = np.atleast_2d(Vmat)
        out = np.zeros((len(Vmat), self.r, self.r), complex)
        E = len(self.e_alpha)
        for s in range(0, E, chunk):
            idx = np.arange(s, min(E, s + chunk))
            K = self._K_cols(idx)
            for t, v in enumerate(Vmat):
                S = np.zeros((len(idx), self.r), complex)
                S[np.arange(len(idx)), self.e_j[idx]] = 2 * v[self.e_alpha[idx]]
                out[t] += K @ S
        return out

    # ---------------- equality constraints ----------------
    def stationarity_gram(self, nrows: int | None = 120, seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
        """Eigen-decomposition ``(w, U)`` (ascending) of the Gram matrix of
        ``h -> rows of H(h) - H(h)^dag``, using ``nrows`` random rows (all rows if None).
        The true Hamiltonian is a null vector for exact data; with noise it is near-null."""
        rng = np.random.default_rng(seed)
        R_all = rng.permutation(self.r)[:self.r if nrows is None else min(nrows, self.r)]
        nV = len(self.V)
        chunk = max(1, int(3e7 // (nV * self.r)))
        Gm = np.zeros((nV, nV))
        E = len(self.e_alpha)
        for c0 in range(0, len(R_all), chunk):
            R = np.sort(R_all[c0:c0 + chunk])
            pos = -np.ones(self.r, np.int64)
            pos[R] = np.arange(len(R))
            A = np.zeros((nV, len(R), self.r), complex)
            for s in range(0, E, 4000):
                idx = np.arange(s, min(E, s + 4000))
                np.add.at(A, (self.e_alpha[idx], slice(None), self.e_j[idx]), 2 * self._K_cols(idx, rows=R).T)
                sel = idx[pos[self.e_j[idx]] >= 0]
                if len(sel):
                    np.add.at(A, (self.e_alpha[sel], pos[self.e_j[sel]], slice(None)),
                              -2 * self._K_cols(sel).T.conj())
            F = A.reshape(nV, -1)
            Gm += (F.conj() @ F.T).real
        return np.linalg.eigh(Gm)

    # ---------------- whitening ----------------
    def whiten(self, gtol: float, dfloor: float) -> "Whitened":
        """Whiten with ``G`` (eigenvalues below ``gtol * max`` dropped) and form ``log Delta``
        with the eigenvalues of the whitened ``D`` floored at ``dfloor`` (a relaxation: raising
        ``Delta`` only loosens the constraint)."""
        g, U = np.linalg.eigh(self.G)
        keep = g > gtol * g.max()
        W = U[:, keep] / np.sqrt(g[keep])
        Dw = W.conj().T @ self.D @ W
        dl, Ud = np.linalg.eigh(0.5 * (Dw + Dw.conj().T))
        floor = max(dfloor, 1e-300)
        L = (Ud * np.log(np.maximum(dl, floor))) @ Ud.conj().T
        return Whitened(self, W, L, g_min_kept=float(g[keep].min()), n_dropped=int((~keep).sum()),
                        delta_min=float(dl.min()), n_floored=int((dl < floor).sum()))


class Whitened:
    """Whitened SDP blocks: ``L = log Delta`` and ``B(v) = Herm(W^dag H(v) W)``."""

    def __init__(self, data: EEBData, W, L, **info):
        self.data, self.W, self.L, self.info = data, W, 0.5 * (L + L.conj().T), info

    def blocks(self, Vmat) -> tuple[list[np.ndarray], list[float]]:
        """Hermitian parts of the whitened ``H(v)`` and their relative anti-Hermitian residuals."""
        out, res = [], []
        for H in self.data.H_of(Vmat):
            Ht = self.W.conj().T @ H @ self.W
            out.append(0.5 * (Ht + Ht.conj().T))
            res.append(float(np.linalg.norm(Ht - Ht.conj().T) / max(np.linalg.norm(Ht), 1e-300)))
        return out, res
