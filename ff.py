"""Exact Gibbs-state Pauli correlators for the TFIM  H = -sum Z_l Z_{l+1} - g sum X_l
via Jordan-Wigner free fermions.

Conventions
-----------
Pauli labels: 0=I, 1=X, 2=Y, 3=Z.  A string on n consecutive sites is indexed by
idx = sum_l mu_l * 4**l  (site 0 = least significant digit).
Majoranas (0-indexed, window-local JW):  g_{2l} = S_{l-1} Z_l,  g_{2l+1} = S_{l-1} Y_l,
S_{l-1} = prod_{m<l} X_m.  Then X_l = i g_{2l} g_{2l+1},  Z_l Z_{l+1} = i g_{2l+1} g_{2l+2}.
"""
import numpy as np

_BYTE_POP = np.array([bin(i).count("1") for i in range(256)], dtype=np.int64)


def popcount(x):
    x = np.ascontiguousarray(x, dtype=np.int64)
    return _BYTE_POP[x.view(np.uint8).reshape(-1, 8)].sum(1).reshape(x.shape)


def lowbit_index(x):
    x = np.asarray(x, dtype=np.int64)
    lb = x & (-x)
    out = np.zeros_like(x)
    nz = lb > 0
    out[nz] = np.round(np.log2(lb[nz].astype(float))).astype(np.int64)
    return out


_PM_CACHE = {}


def pauli_monomials(n):
    """For every Pauli string on n sites: (mask, phase) with  P = phase * gamma_mask (ordered)."""
    if n in _PM_CACHE:
        return _PM_CACHE[n]
    masks = np.zeros(1, np.int64)
    ph = np.ones(1, complex)
    for l in range(n):
        low = (1 << (2 * l)) - 1
        opts = [(0, 1.0),
                ((1 << 2 * l) | (1 << (2 * l + 1)), 1j),        # X
                (low | (1 << (2 * l + 1)), 1j ** l),              # Y = S g_{2l+1}
                (low | (1 << (2 * l)), 1j ** l)]                  # Z = S g_{2l}
        nm, npf = [], []
        for m, p in opts:
            N = np.zeros_like(masks)
            for t in range(2 * l):
                if (m >> t) & 1:
                    N += popcount(masks >> (t + 1))
            nm.append(masks ^ m)
            npf.append(ph * p * (1 - 2 * (N & 1)))
        masks = np.concatenate(nm)
        ph = np.concatenate(npf)
    _PM_CACHE[n] = (masks, ph)
    return masks, ph


_DP_CACHE = {}


def _dp_struct(nb):
    if nb in _DP_CACHE:
        return _DP_CACHE[nb]
    allm = np.arange(1 << nb, dtype=np.int64)
    pc = popcount(allm)
    lb = lowbit_index(allm)
    groups = []
    for c in range(1, nb // 2 + 1):
        S = allm[pc == 2 * c]
        s1 = lb[S]
        per_j = []
        for j in range(nb):
            sel = np.nonzero(((S >> j) & 1).astype(bool) & (s1 < j))[0]
            Ss = S[sel]
            s1s = s1[sel]
            between = popcount(Ss & ((1 << j) - 1)) - 1
            sign = (1 - 2 * (between & 1)).astype(float)
            per_j.append((sel, s1s, sign, Ss ^ (1 << j) ^ (np.int64(1) << s1s)))
        groups.append((S, per_j))
    _DP_CACHE[nb] = groups
    return groups


def all_subset_pf(A):
    """Pfaffians of every principal submatrix (indexed by bitmask) of antisymmetric A."""
    nb = A.shape[0]
    pf = np.zeros(1 << nb, complex)
    pf[0] = 1.0
    for S, per_j in _dp_struct(nb):
        acc = np.zeros(len(S), complex)
        for j, (sel, s1s, sign, rem) in enumerate(per_j):
            if len(sel):
                acc[sel] += sign * A[s1s, j] * pf[rem]
        pf[S] = acc
    return pf


def pfaffian(A):
    """Parlett-Reid Pfaffian of a complex antisymmetric matrix (after M. Wimmer)."""
    A = np.array(A, dtype=complex, copy=True)
    n = A.shape[0]
    if n % 2:
        return 0.0
    val = 1.0 + 0j
    for k in range(0, n - 1, 2):
        kp = k + 1 + np.abs(A[k + 1:, k]).argmax()
        if kp != k + 1:
            A[[k + 1, kp], k:] = A[[kp, k + 1], k:]
            A[k:, [k + 1, kp]] = A[k:, [kp, k + 1]]
            val *= -1
        if A[k + 1, k] == 0:
            return 0.0
        tau = A[k, k + 2:] / A[k, k + 1]
        val *= A[k, k + 1]
        if k + 2 < n:
            A[k + 2:, k + 2:] += np.outer(tau, A[k + 2:, k + 1]) - np.outer(A[k + 2:, k + 1], tau)
    return val


class TFIMGibbs:
    """Gibbs state exp(-beta H) of an open TFIM chain of N sites (use the bulk as the infinite chain)."""

    def __init__(self, N, g, beta, J=1.0):
        self.N, self.g, self.beta = N, g, beta
        A = np.zeros((2 * N, 2 * N))
        for l in range(N):
            A[2 * l, 2 * l + 1] = -2 * g
            if l + 1 < N:
                A[2 * l + 1, 2 * l + 2] = -2 * J
        A = A - A.T                      # H = (i/4) sum A_ab g_a g_b
        w, U = np.linalg.eigh(1j * A)
        # two-point function <g_a g_b> = delta_ab + T_ab with T = tanh(beta * iA / 2)
        self.T = (U * np.tanh(beta * w / 2)) @ U.conj().T
        self.T = 0.5 * (self.T - self.T.T)   # enforce antisymmetry

    def maj(self, s0, n):
        return np.arange(2 * s0, 2 * (s0 + n))

    def contiguous_table(self, s0, n):
        """<P> for all 4^n Pauli strings on sites [s0, s0+n)."""
        idx = self.maj(s0, n)
        pf = all_subset_pf(self.T[np.ix_(idx, idx)])
        masks, ph = pauli_monomials(n)
        return ph * pf[masks]

    def glued_table(self, f0, nF, s0, nS):
        """<P_F (x) Q_S> for F=[f0,f0+nF), S=[s0,s0+nS), s0 >= f0+nF.  Index idx_F + 4^nF * idx_S."""
        assert s0 >= f0 + nF
        X = np.concatenate([self.maj(f0, nF), self.maj(s0, nS)])
        Mi = np.arange(2 * (f0 + nF), 2 * s0)
        AXX = self.T[np.ix_(X, X)]
        masks, ph = pauli_monomials(nF + nS)
        tab0 = ph * all_subset_pf(AXX)[masks]
        if len(Mi) == 0:
            return tab0
        AMM = self.T[np.ix_(Mi, Mi)]
        AXM = self.T[np.ix_(X, Mi)]
        AMX = self.T[np.ix_(Mi, X)]
        Aeff = AXX - AXM @ np.linalg.solve(AMM, AMX)
        Aeff = 0.5 * (Aeff - Aeff.T)
        PM = (1j ** (len(Mi) // 2)) * pfaffian(AMM)       # <prod_{M} X>
        tab1 = PM * ph * all_subset_pf(Aeff)[masks]
        Fpart = np.arange(4 ** (nF + nS)) % (4 ** nF)
        Fodd = (string_parity(Fpart, nF) == 1)
        return np.where(Fodd, tab1, tab0)


def string_digits(idx, n):
    idx = np.asarray(idx)
    return np.stack([(idx // 4 ** l) % 4 for l in range(n)], axis=-1)


def string_parity(idx, n):
    d = string_digits(idx, n)
    return (((d == 2) | (d == 3)).sum(-1)) % 2
