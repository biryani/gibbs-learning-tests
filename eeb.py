"""Noise-free test of the matrix-EEB Hamiltonian-learning SDP (Artymowicz, arXiv:2403.18061)
on an open n-site chain, formulated exactly as in the paper (no symmetry reductions):

  perturbing set  P = all geometrically k-local Pauli strings on the chain
  variational set   = all geometrically 2-local Pauli strings (3n + 9(n-1) terms)
  SDP:  min mu  s.t.  log(Delta) + H(h) + mu*I >= 0,   H(h) - H(h)^dag = 0
with T absorbed into h (so the target is beta*H_true).

Data: exact Gibbs state by full diagonalization; every needed correlator is a single Pauli
expectation value looked up from the full Pauli table of rho (4^n numbers).
"""
import numpy as np
import time

# ---------------- single-site Pauli algebra ----------------
PR = np.zeros((4, 4), np.int64)   # label of sigma_a sigma_b
PE = np.zeros((4, 4), np.int64)   # phase exponent (power of i)
for a in range(4):
    for b in range(4):
        if a == 0:
            PR[a, b] = b
        elif b == 0 or a == b:
            PR[a, b] = a if b == 0 else 0
        else:
            PR[a, b] = 6 - a - b
            PE[a, b] = 1 if (a, b) in [(1, 2), (2, 3), (3, 1)] else 3
IPOW = np.array([1, 1j, -1, -1j])
SIG = np.array([np.eye(2), [[0, 1], [1, 0]], [[0, -1j], [1j, 0]], [[1, 0], [0, -1]]], dtype=complex)


def encode(dig):
    n = dig.shape[-1]
    return dig @ (4 ** np.arange(n - 1, -1, -1, dtype=np.int64))


def mul(A, B):
    """Pauli strings (digit arrays, broadcastable): returns digits, phase-exponent of A*B."""
    return PR[A, B], PE[A, B].sum(-1) % 4


def anticommutes(A, B):
    return (((A != 0) & (B != 0) & (A != B)).sum(-1) % 2).astype(bool)


# ---------------- model / Gibbs state ----------------
def kron_op(n, ops):
    out = np.array([[1.0 + 0j]])
    for l in range(n):
        out = np.kron(out, SIG[ops.get(l, 0)])
    return out


def tfim_terms(n, g, J=1.0):
    """Hamiltonian as list of (digits, coeff)."""
    terms = []
    for l in range(n - 1):
        d = np.zeros(n, np.int64); d[l] = d[l + 1] = 3
        terms.append((d, -J))
    for l in range(n):
        d = np.zeros(n, np.int64); d[l] = 1
        terms.append((d, -g))
    return terms


def dense_from_terms(n, terms):
    H = np.zeros((2 ** n, 2 ** n), complex)
    for d, c in terms:
        H += c * kron_op(n, {l: int(d[l]) for l in range(n) if d[l]})
    return H


def gibbs(H, beta):
    w, V = np.linalg.eigh(H)
    p = np.exp(-beta * (w - w[0]))
    p /= p.sum()
    return (V * p) @ V.conj().T


def pauli_table(rho, n):
    """T[encode(dig)] = tr(rho P_dig) for all 4^n strings (site 0 = most significant)."""
    X = rho.reshape(1, 2 ** n, 2 ** n)
    for _ in range(n):
        m, D = X.shape[0], X.shape[1] // 2
        X = X.reshape(m, 2, D, 2, D)
        X = np.einsum('qrace,scr->qsae', X, SIG, optimize=True).reshape(m * 4, D, D)
    return X.reshape(-1)


# ---------------- operator sets ----------------
def geometrically_local(n, k):
    """All Pauli strings whose support fits in k consecutive sites (each counted once)."""
    out = []
    for x in range(n):
        for e in range(1, k + 1):
            if x + e > n:
                break
            if e == 1:
                for a in (1, 2, 3):
                    d = np.zeros(n, np.int64); d[x] = a; out.append(d)
            else:
                mids = np.indices([4] * (e - 2)).reshape(e - 2, -1).T if e > 2 else np.zeros((1, 0), np.int64)
                for a in (1, 2, 3):
                    for b in (1, 2, 3):
                        for mid in mids:
                            d = np.zeros(n, np.int64); d[x] = a; d[x + e - 1] = b; d[x + 1:x + e - 1] = mid
                            out.append(d)
    return np.array(out)


# ---------------- the EEB problem ----------------
class EEBProblem:
    def __init__(self, T, n, k, verbose=True, kv=2):
        t0 = time.time()
        self.T, self.n, self.k = T, n, k
        self.ev = T if callable(T) else (lambda d: T[encode(d)])
        self.P = geometrically_local(n, k)            # perturbing operators a_i
        self.V = geometrically_local(n, kv)           # variational terms h_alpha (geometrically kv-local)
        r = self.r = len(self.P)
        self.m = self.ev(self.P).real               # <a_i>
        # G_ij = <a_i a_j> - m_i m_j ;  D_ij = <a_j a_i> - m_i m_j = conj(G_ij)
        G = np.empty((r, r), complex)
        for s in range(0, r, 256):
            dig, e = mul(self.P[s:s + 256, None, :], self.P[None, :, :])
            G[s:s + 256] = IPOW[e] * self.ev(dig)
        G -= np.outer(self.m, self.m)
        self.G = 0.5 * (G + G.conj().T)
        self.D = self.G.conj()
        # commutator list: [h_alpha, a_j] = 2 h_alpha a_j when they anticommute
        ac = anticommutes(self.V[:, None, :], self.P[None, :, :])
        al, jj = np.nonzero(ac)
        dig, e = mul(self.V[al], self.P[jj])
        self.e_alpha, self.e_j, self.e_dig, self.e_ph = al, jj, dig, IPOW[e]
        if verbose:
            print(f"  n={n} k={k}: r={r} perturbing ops, {len(self.V)} variational terms, "
                  f"{len(al)} commutator terms  ({time.time()-t0:.1f}s)", flush=True)

    def K_cols(self, idx, rows=None):
        """K[i,e] = <a_i P_e> - m_i <P_e>, with P_e = h_alpha a_j including its phase."""
        P = self.P if rows is None else self.P[rows]
        m = self.m if rows is None else self.m[rows]
        dig, e = mul(P[:, None, :], self.e_dig[idx][None, :, :])
        K = IPOW[e] * self.ev(dig)
        K -= np.outer(m, self.ev(self.e_dig[idx]))
        return K * self.e_ph[idx][None, :]

    def H_of(self, Vmat, chunk=1500):
        """H(v)_{ij} = <a_i [v, a_j]>_c for each row v of Vmat (coefficients on self.V)."""
        Vmat = np.atleast_2d(Vmat)
        out = np.zeros((len(Vmat), self.r, self.r), complex)
        E = len(self.e_alpha)
        for s in range(0, E, chunk):
            idx = np.arange(s, min(E, s + chunk))
            K = self.K_cols(idx)
            for t, v in enumerate(Vmat):
                w = 2 * v[self.e_alpha[idx]]
                S = np.zeros((len(idx), self.r), complex)
                S[np.arange(len(idx)), self.e_j[idx]] = w
                out[t] += K @ S
        return out

    def stationarity_nullspace(self, nrows=120, tol=1e-9, seed=0, chunk=None):
        """Null space of h -> H(h) - H(h)^dag using a random subset of rows (a superset of the
        true null space).  Gram matrix accumulated over row chunks to bound memory."""
        rng = np.random.default_rng(seed)
        Rall = rng.permutation(self.r)[:min(nrows, self.r)]
        nV = len(self.V)
        if chunk is None:
            chunk = max(1, int(3e7 // (nV * self.r)))
        Gm = np.zeros((nV, nV))
        E = len(self.e_alpha)
        for c0 in range(0, len(Rall), chunk):
            R = np.sort(Rall[c0:c0 + chunk])
            pos = -np.ones(self.r, np.int64); pos[R] = np.arange(len(R))
            A = np.zeros((nV, len(R), self.r), complex)
            for s in range(0, E, 4000):
                idx = np.arange(s, min(E, s + 4000))
                KR = 2 * self.K_cols(idx, rows=R)
                np.add.at(A, (self.e_alpha[idx], slice(None), self.e_j[idx]), KR.T)
                sel = idx[pos[self.e_j[idx]] >= 0]
                if len(sel):
                    Kf = 2 * self.K_cols(sel)
                    np.add.at(A, (self.e_alpha[sel], pos[self.e_j[sel]], slice(None)), -Kf.T.conj())
            F = A.reshape(nV, -1)
            Gm += (F.conj() @ F.T).real
        w, U = np.linalg.eigh(Gm)
        null = U[:, w < tol * w.max()].T
        return null, w

    def whiten(self, gtol=1e-13, dfloor=0.0):
        g, U = np.linalg.eigh(self.G)
        keep = g > gtol * g.max()
        self.W = U[:, keep] / np.sqrt(g[keep])
        self.n_dropped = int((~keep).sum())
        Dl = self.W.conj().T @ self.D @ self.W
        dl, Ud = np.linalg.eigh(0.5 * (Dl + Dl.conj().T))
        self.delta_min = dl.min()
        self.n_small_delta = int((dl < max(dfloor, 1e-300)).sum())
        self.logDelta = (Ud * np.log(np.maximum(dl, max(dfloor, 1e-300)))) @ Ud.conj().T
        return self

    def reduce(self, Hs):
        """Whitened Hermitian parts and anti-Hermitian residual norms."""
        out, res = [], []
        for H in Hs:
            Ht = self.W.conj().T @ H @ self.W
            out.append(0.5 * (Ht + Ht.conj().T))
            res.append(np.linalg.norm(Ht - Ht.conj().T) / max(np.linalg.norm(Ht), 1e-300))
        return out, res


def lam_min(M):
    w, U = np.linalg.eigh(M)
    return w[0], U[:, 0]


def maximize_lmin(L, Bs, box=200.0, tol=1e-10, maxit=300):
    """max_c lambda_min(L + sum_t c_t B_t): concave. 1-D: bisection on the supergradient.
    p-D: Kelley cutting planes (scipy linprog)."""
    p = len(Bs)

    def f(c):
        M = L + sum(ct * B for ct, B in zip(c, Bs))
        lm, u = lam_min(M)
        return lm, np.array([np.vdot(u, B @ u).real for B in Bs])

    if p == 1:
        lo, hi = -box, box
        flo, glo = f([lo]); fhi, ghi = f([hi])
        assert glo[0] > 0 > ghi[0], "maximizer outside box"
        while hi - lo > tol * max(1, abs(hi)):
            mid = 0.5 * (lo + hi)
            fm, gm = f([mid])
            if gm[0] > 0:
                lo = mid
            else:
                hi = mid
        c = np.array([0.5 * (lo + hi)])
        return c, f(c)[0]
    from scipy.optimize import linprog
    cuts_A, cuts_b = [], []
    c = np.zeros(p); best = (-np.inf, c)
    for it in range(maxit):
        fv, gv = f(c)
        if fv > best[0]:
            best = (fv, c.copy())
        # t <= fv + g.(x - c)  ->  t - g.x <= fv - g.c
        cuts_A.append(np.r_[-gv, 1.0]); cuts_b.append(fv - gv @ c)
        res = linprog(np.r_[np.zeros(p), -1.0], A_ub=np.array(cuts_A), b_ub=np.array(cuts_b),
                      bounds=[(-box, box)] * p + [(None, None)], method="highs")
        ub = -res.fun
        c = res.x[:p]
        if ub - best[0] < tol * max(1, abs(best[0])):
            break
    return best[1], best[0]


def feasible_interval(L, B, s_in, eps=1e-10, smax=1e4, tol=1e-12):
    """{s : lambda_min(L + s B) >= -eps*scale}, an interval containing s_in (bisection on each side)."""
    scale = max(1.0, np.abs(np.linalg.eigvalsh(L)).max())
    feas = lambda s: lam_min(L + s * B)[0] >= -eps * scale * max(1, abs(s))
    assert feas(s_in)
    out = []
    for direction in (-1, 1):
        a, step = s_in, max(1e-3, 0.05 * abs(s_in))
        b = s_in + direction * step
        while feas(b):
            a, step = b, 2 * step
            b = s_in + direction * step
            if abs(b) > smax:
                return None
        while abs(b - a) > tol * max(1, abs(a)):
            mid = 0.5 * (a + b)
            a, b = (mid, b) if feas(mid) else (a, mid)
        out.append(a)
    return tuple(out)
