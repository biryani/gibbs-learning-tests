"""Model Hamiltonians on open chains and their Gibbs states.

Hamiltonians are returned both as a list of ``(digits, coeff)`` terms (the learning target) and as
a QuTiP operator. Gibbs states are computed by full diagonalisation with the ground energy shifted
to zero, so they stay finite at large beta.
"""
from __future__ import annotations

import numpy as np

from .paulis import DTYPE, to_qobj

Terms = list  # list[tuple[np.ndarray, float]]


def _zz(n, i, j):
    d = np.zeros(n, DTYPE)
    d[i] = d[j] = 3
    return d


def _x(n, i):
    d = np.zeros(n, DTYPE)
    d[i] = 1
    return d


def tfim_terms(n: int, g: float, J: float = 1.0) -> Terms:
    """Open transverse-field Ising chain ``H = -J sum Z_i Z_{i+1} - g sum X_i``."""
    return [(_zz(n, i, i + 1), -J) for i in range(n - 1)] + [(_x(n, i), -g) for i in range(n)]


def disordered_nnn_terms(n: int, seed: int = 7, gbar: float = 0.5) -> tuple[Terms, dict]:
    """``H = -sum J_i Z_i Z_{i+1} - sum K_i Z_i Z_{i+2} - sum g_i X_i`` with
    ``J ~ U[0.7, 1.3]``, ``K ~ U[0.1, 0.4]``, ``g ~ U[gbar - 0.2, gbar + 0.2]``.
    Draw order matches ``sweep_dis.disordered_terms``, so the same seed gives the same chain."""
    rng = np.random.default_rng(seed)
    J = rng.uniform(0.7, 1.3, n - 1)
    K = rng.uniform(0.1, 0.4, n - 2)
    g = rng.uniform(gbar - 0.2, gbar + 0.2, n)
    terms = ([(_zz(n, i, i + 1), -J[i]) for i in range(n - 1)]
             + [(_zz(n, i, i + 2), -K[i]) for i in range(n - 2)]
             + [(_x(n, i), -g[i]) for i in range(n)])
    return terms, dict(J=J, K=K, g=g)


def hamiltonian_qobj(terms: Terms):
    """Sum of the terms as a QuTiP operator."""
    H = None
    for d, c in terms:
        op = c * to_qobj(d)
        H = op if H is None else H + op
    return H


def _dense(H) -> np.ndarray:
    return H.full() if hasattr(H, "full") else np.asarray(H)


def gibbs_state(H, beta: float, as_qobj: bool = True):
    """``exp(-beta H) / Z`` for a QuTiP or dense Hamiltonian.

    Real Hamiltonians (such as the models above) give a real density matrix, which halves memory.
    ``as_qobj=False`` returns the ndarray without the extra copy a ``Qobj`` makes."""
    Hd = _dense(H)
    if np.abs(Hd.imag).max() == 0:
        Hd = Hd.real
    w, V = np.linalg.eigh(Hd)
    del Hd
    p = np.exp(-beta * (w - w[0]))
    p /= p.sum()
    rho = (V * p) @ V.conj().T
    if not as_qobj:
        return rho
    import qutip

    n = int(round(np.log2(rho.shape[0])))
    return qutip.Qobj(rho, dims=[[2] * n, [2] * n])
