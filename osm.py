"""Operator score matching (Shukla, Jayakumar, Lokhov, arXiv:2609.25246) on an open n-site chain,
noise-free (exact Gibbs state), T absorbed into theta.

  model      H_theta = sum_i theta_i h_i          (h_i: same variational Pauli set as the SDP runs)
  directions F in {X_m, Z_m : m = 0..n-1}          (paper Sec. II.3 / III.2, single-site sigma^x, sigma^z)
  score      D^(d) H = sum_{l=1}^d (-1)^{l+1}/l! [H,F]_l          (paper Eq. 12, Taylor truncation)
  loss       L(theta) = sum_F <(D H)^dag (D H)>_rho - 2 Re <[F, D H]>_rho   (paper Eq. 8, IBP form)

Every <.>_rho involves operators supported in the depth-d light cone of F, so it is evaluated with
the reduced density matrix on that window (dense 2^W x 2^W matrices).  Gradient: exact reverse-mode
(adjoint of ad_H under the Hilbert-Schmidt product).  Minimiser: damped Newton with a finite-
difference Hessian of the exact gradient (exact for d=1, where L is quadratic).
"""
import numpy as np, math
import scipy.optimize as so
from eeb import SIG


def span(dig):
    nz = np.nonzero(dig)[0]
    return nz[0], nz[-1]


def pauli_cols(dig_w):
    """For a Pauli string on W sites (site 0 most significant): flip mask x and vals[b] = P[b^x, b]."""
    W = len(dig_w)
    x = 0
    v = np.ones(1, complex)
    for s, a in enumerate(dig_w):
        S = SIG[a]
        fx = 1 if a in (1, 2) else 0
        x |= fx << (W - 1 - s)
        v = np.kron(v, np.array([S[0 ^ fx, 0], S[1 ^ fx, 1]]))
    return x, v


def reduced(rho, n, lo, W):
    a, b = 2 ** lo, 2 ** (n - lo - W)
    R = rho.reshape(a, 2 ** W, b, a, 2 ** W, b)
    return np.einsum('iajibj->ab', R, optimize=True)


class DirectionDense:
    """Reference implementation with dense matrix products (used by test_osm_fast.py)."""
    def __init__(self, rho, n, m, a, V, d):
        # light cone of depth d: grow the interval by every variational term that overlaps it
        lo, hi = m, m
        spans = [span(t) for t in V]
        for _ in range(d):
            nlo, nhi = lo, hi
            for s0, s1 in spans:
                if s1 >= lo and s0 <= hi:
                    nlo, nhi = min(nlo, s0), max(nhi, s1)
            lo, hi = nlo, nhi
        self.lo, self.W = lo, hi - lo + 1
        W, N = self.W, 2 ** self.W
        self.rho = reduced(rho, n, lo, W)
        self.idx = np.array([i for i, (s0, s1) in enumerate(spans) if s0 >= lo and s1 <= hi])
        self.cols = [pauli_cols(V[i][lo:hi + 1]) for i in self.idx]
        fd = np.zeros(W, np.int64); fd[m - lo] = a
        x, v = pauli_cols(fd)
        self.F = np.zeros((N, N), complex); self.F[np.arange(N) ^ x, np.arange(N)] = v
        self.ar = np.arange(N)
        self.c = [(-1) ** (l + 1) / math.factorial(l) for l in range(d + 1)]
        self.d = d
        self.rF = self.rho @ self.F - self.F @ self.rho            # [rho, F]

    def H(self, th):
        N = 2 ** self.W
        H = np.zeros((N, N), complex)
        for i, (x, v) in zip(self.idx, self.cols):
            H[self.ar ^ x, self.ar] += th[i] * v
        return H

    def loss_grad(self, th, need_grad=True):
        H, F, rho, d, c = self.H(th), self.F, self.rho, self.d, self.c
        B = [F]
        for _ in range(d):
            B.append(H @ B[-1] - B[-1] @ H)
        D = sum(c[l] * B[l] for l in range(1, d + 1))
        Dr = D @ rho
        L = np.real(np.sum(np.conj(D) * Dr)) - 2 * np.real(np.sum(self.rF.T * D))
        if not need_grad:
            return L, None
        Y = Dr - (F @ rho - rho @ F)
        A = c[d] * Y
        M = B[d - 1] @ A.conj().T - A.conj().T @ B[d - 1]
        for l in range(d - 1, 0, -1):
            A = c[l] * Y + H @ A - A @ H
            Ah = A.conj().T
            M += B[l - 1] @ Ah - Ah @ B[l - 1]
        g = np.zeros(len(th))
        for i, (x, v) in zip(self.idx, self.cols):
            g[i] = 2 * np.real(np.sum(v * M[self.ar, self.ar ^ x]))
        return L, g


_RHO_CACHE = {}


def reduced_cached(rho, n, lo, W):
    key = (id(rho), lo, W)
    if key not in _RHO_CACHE:
        _RHO_CACHE[key] = reduced(rho, n, lo, W)
    return _RHO_CACHE[key]


class Direction:
    """Same loss/gradient as DirectionDense, but H and F are applied through their Pauli structure:
    H = sum_x (flip mask x) h_x, with H[b^x, b] = h_x[b].  Products with H cost O(#masks * 4^W)
    instead of O(8^W); the only dense matmul left is D @ rho.  The gradient only needs the entries
    M[b, b^x] on the masks of the variational terms, computed as row/column dot products."""

    def __init__(self, rho, n, m, a, V, d):
        lo, hi = m, m
        spans = [span(t) for t in V]
        for _ in range(d):
            nlo, nhi = lo, hi
            for s0, s1 in spans:
                if s1 >= lo and s0 <= hi:
                    nlo, nhi = min(nlo, s0), max(nhi, s1)
            lo, hi = nlo, nhi
        self.lo, self.W = lo, hi - lo + 1
        W, N = self.W, 2 ** self.W
        self.rho = reduced_cached(rho, n, lo, W)
        self.idx = np.array([i for i, (s0, s1) in enumerate(spans) if s0 >= lo and s1 <= hi])
        groups = {}
        for j, i in enumerate(self.idx):
            x, v = pauli_cols(V[i][lo:hi + 1])
            groups.setdefault(x, []).append((j, v))
        self.masks = list(groups)
        self.mask_j = [np.array([j for j, _ in groups[x]]) for x in self.masks]
        self.mask_v = [np.array([v for _, v in groups[x]]) for x in self.masks]     # (n_terms_x, N)
        fd = np.zeros(W, np.int64); fd[m - lo] = a
        self.fx, self.fv = pauli_cols(fd)
        self.ar = np.arange(N)
        self.perm = {x: self.ar ^ x for x in self.masks + [self.fx]}
        self.c = [(-1) ** (l + 1) / math.factorial(l) for l in range(d + 1)]
        self.d = d

    def _hx(self, th):
        t = th[self.idx]
        return [t[js] @ vs for js, vs in zip(self.mask_j, self.mask_v)]

    def _comm(self, hx, B):
        out = np.zeros_like(B)
        for x, h in zip(self.masks, hx):
            p = self.perm[x]
            out += h[p][:, None] * B[p, :]
            out -= B[:, p] * h[None, :]
        return out

    def _Fleft(self, B):   # F @ B
        p = self.perm[self.fx]
        return self.fv[p][:, None] * B[p, :]

    def _Fright(self, B):  # B @ F
        p = self.perm[self.fx]
        return B[:, p] * self.fv[None, :]

    def loss_grad(self, th, need_grad=True):
        hx, rho, d, c = self._hx(th), self.rho, self.d, self.c
        N = 2 ** self.W
        F = np.zeros((N, N), complex); F[self.perm[self.fx], self.ar] = self.fv
        B = [F]
        D = np.zeros_like(F)
        for l in range(1, d + 1):
            Bl = self._comm(hx, B[-1])
            D += c[l] * Bl
            if l < d:
                B.append(Bl)
            del Bl
        Dr = D @ rho
        FD = self._Fleft(D) - self._Fright(D)
        L = np.real(np.vdot(D, Dr)) - 2 * np.real(np.sum(rho.T * FD))
        del FD
        if not need_grad:
            return L, None
        Y = Dr - (self._Fleft(rho) - self._Fright(rho))
        del Dr, D
        mvec = [np.zeros(N, complex) for _ in self.masks]
        A = c[d] * Y
        for l in range(d, 0, -1):
            if l < d:
                A = c[l] * Y + self._comm(hx, A)
            P, Ac = B[l - 1], A.conj()
            for k, x in enumerate(self.masks):
                p = self.perm[x]
                # M = P A^dag - A^dag P ;  M[b, b^x]
                mvec[k] += np.sum(P * Ac[p, :], axis=1) - np.sum(Ac * P[:, p], axis=0)
        g = np.zeros(len(th))
        for k, (js, vs) in enumerate(zip(self.mask_j, self.mask_v)):
            g[self.idx[js]] = 2 * np.real(vs @ mvec[k])
        return L, g


class OSM:
    def __init__(self, rho, n, V, d, dirs=(1, 3)):
        self.V, self.d, self.nV = V, d, len(V)
        self.dirs = [Direction(rho, n, m, a, V, d) for m in range(n) for a in dirs]
        self.Wmax = max(D.W for D in self.dirs)
        self.nevals = 0
        self.pool = None

    def fg(self, th):
        self.nevals += 1
        L, g = 0.0, np.zeros(self.nV)
        for D in self.dirs:
            l, gi = D.loss_grad(th)
            L += l; g += gi
        return L, g

    # ---- parallel per-direction passes (each direction only touches the parameters in its window) ----
    def _pass(self, th, hess):
        global _P
        _P = self
        args = [(j, th, hess) for j in range(len(self.dirs))]
        if self.pool is None:
            res = [_work(a) for a in args]
        else:
            res = self.pool.map(_work, args, chunksize=1)
        L, g, Hs = 0.0, np.zeros(self.nV), np.zeros((self.nV, self.nV)) if hess else None
        for j, (l, gl, hl) in enumerate(res):
            ix = self.dirs[j].idx
            L += l; g[ix] += gl
            if hess:
                Hs[np.ix_(ix, ix)] += hl
        self.nevals += 1
        return L, g, (0.5 * (Hs + Hs.T) if hess else None)

    def solve(self, th0, maxit=60, verbose=False, procs=8):
        """Damped Newton (FD Hessian of the exact gradient, Levenberg shift if not PD, backtracking)."""
        import multiprocessing as mp
        global _P
        _P = self
        self.pool = mp.get_context('fork').Pool(procs) if procs > 1 else None
        try:
            th = th0.copy(); lam = 0.0
            for it in range(maxit):
                L, g, Hs = self._pass(th, True)
                w = np.linalg.eigvalsh(Hs)
                shift = 0.0 if w[0] > 1e-10 * w[-1] else (-w[0] + 1e-6 * w[-1])
                step = np.linalg.solve(Hs + shift * np.eye(self.nV), -g)
                t = 1.0
                while t > 1e-8:
                    Lt = self._pass(th + t * step, False)[0]
                    if Lt <= L + 1e-13 * abs(L) + 1e-14:
                        break
                    t *= 0.5
                th = th + t * step
                info = dict(iters=it + 1, hess_min=float(w[0]), hess_max=float(w[-1]), last_step=float(np.abs(t * step).max()))
                if verbose:
                    print(f"   newton {it}: L={L:.14e} |g|={np.abs(g).max():.1e} step={np.abs(t*step).max():.1e} t={t:g} hess[{w[0]:.2e},{w[-1]:.2e}]", flush=True)
                if np.abs(t * step).max() < 1e-12 * max(1.0, np.abs(th).max()) or t <= 1e-8:
                    break
            L, g, _ = self._pass(th, False)
            info.update(loss=float(L), grad=float(np.abs(g).max()))
            return th, info
        finally:
            if self.pool is not None:
                self.pool.close(); self.pool.join(); self.pool = None


    def solve_adam(self, th0, lr=1e-2, steps=20000, b1=0.9, b2=0.999, eps=1e-12, procs=4,
                   log_every=0, ref=None, decay=True):
        """Adam on the same loss (exact gradient).  Learning rate decays as lr/sqrt(1+t/1000) if decay."""
        import multiprocessing as mp
        global _P
        _P = self
        self.pool = mp.get_context('fork').Pool(procs) if procs > 1 else None
        try:
            th = th0.copy(); m = np.zeros_like(th); v = np.zeros_like(th); hist = []
            for t in range(1, steps + 1):
                L, g, _ = self._pass(th, False)
                m = b1 * m + (1 - b1) * g; v = b2 * v + (1 - b2) * g * g
                a = lr / np.sqrt(1 + t / 1000) if decay else lr
                th = th - a * (m / (1 - b1 ** t)) / (np.sqrt(v / (1 - b2 ** t)) + eps)
                if log_every and (t % log_every == 0 or t == 1):
                    rec = dict(step=t, loss=float(L), grad=float(np.abs(g).max()))
                    if ref is not None:
                        rec.update({k: float(np.abs(th - r).max()) for k, r in ref.items()})
                    hist.append(rec)
            L, g, _ = self._pass(th, False)
            return th, dict(loss=float(L), grad=float(np.abs(g).max()), steps=steps, hist=hist)
        finally:
            if self.pool is not None:
                self.pool.close(); self.pool.join(); self.pool = None

    def solve_lbfgs(self, th0, maxiter=3000, procs=8):
        import multiprocessing as mp
        global _P
        _P = self
        self.pool = mp.get_context('fork').Pool(procs) if procs > 1 else None
        try:
            f = lambda th: self._pass(th, False)[:2]
            r = so.minimize(f, th0, jac=True, method='L-BFGS-B',
                            options=dict(maxiter=maxiter, maxfun=2 * maxiter, ftol=1e-16, gtol=1e-11, maxcor=50))
            L, g, _ = self._pass(r.x, False)
            return r.x, dict(loss=float(L), grad=float(np.abs(g).max()), iters=int(r.nit), hess_min=float('nan'),
                             optimizer='lbfgs', message=str(r.message))
        finally:
            if self.pool is not None:
                self.pool.close(); self.pool.join(); self.pool = None

_P = None


def _work(a):
    j, th, hess = a
    D = _P.dirs[j]
    l, g = D.loss_grad(th)
    gl = g[D.idx]
    if not hess:
        return l, gl, None
    eps = 1.0 if D.d == 1 else 1e-4
    hl = np.zeros((len(D.idx), len(D.idx)))
    for c, i in enumerate(D.idx):
        e = np.zeros(len(th)); e[i] = eps
        hl[:, c] = (D.loss_grad(th + e)[1][D.idx] - D.loss_grad(th - e)[1][D.idx]) / (2 * eps)
    return l, gl, hl
