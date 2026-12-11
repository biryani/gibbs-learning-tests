"""Gibbs-state Pauli expectation values of long chains from a purified matrix-product state.

**State.** ``rho = exp(-beta H) / Z`` is represented by a purification ``|psi>`` on physical
``p`` and ancilla ``q`` qubits, ``rho = tr_q |psi><psi|``, with ``|psi> ∝ exp(-beta H / 2) ⊗ 1_q
|Bell>^{⊗n}`` (the infinite-temperature purification is a product of Bell pairs). Each MPS site
carries the pair ``(p, q)`` as one leg of dimension 4 (index ``2 p + q``), so TeNPy sees a plain
MPS and every operator acts as ``O ⊗ 1_q``.

**Evolution.** Supported Hamiltonians are ``H = H_Z + H_X``: ``H_Z`` a sum of Z-strings whose
support fits in 3 consecutive sites (fields, nearest- and next-nearest-neighbour ZZ, ...) and
``H_X`` a sum of single-site X fields (the disordered NNN chain, the TFIM). Both exponentials are
exact and cheap: ``exp(-t H_Z)`` is diagonal, an MPO of bond dimension 4 that carries the last two
bits; ``exp(-t H_X)`` is a product of single-site gates. Imaginary time ``beta / 2`` is split into
steps of ``dt`` and each step is a symmetric composition of Strang splittings
``S(t) = exp(-t H_X / 2) exp(-t H_Z) exp(-t H_X / 2)`` (``order`` 2: Strang; 4: Suzuki's
5-stage fractal; 6: the fractal iterated, 25 stages). Each Strang stage is one MPO (bond 4)
applied with TeNPy (``MPO.apply``, SVD compression to ``chi``). The only errors are the splitting
error ``O(dt**order)`` and SVD truncation; there is no MPO approximation (W_I/W_II) and no
site grouping.

**Evaluation** (pure numpy on the right-canonical tensors, real arithmetic: ``H`` is real, so the
MPS is real and ``<P> = Re(i**nY * t)`` with ``t`` the contraction with ``Ỹ = -iY`` real):

* arbitrary strings: each string is cut at its largest identity gap into a left part and a right
  part. Left parts are contracted from ``S**2`` on their first bond (prefix trie, batched) and then
  pushed rightwards through identity sites in one sweep; right parts are contracted leftwards from
  the identity (suffix trie). The value is the overlap of the two ``chi x chi`` environments at the
  cut, so the r**2 products of a few hundred local strings cost a few hundred environments;
* windows: the reduced density matrix on ``W`` consecutive sites (meet in the middle) and the
  ``4**W`` window Pauli values from it.

Values are cached. :func:`purified_gibbs` builds the state, :func:`gibbs_mps` builds it once per
parameter set and stores it under ``results/tn``.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import time

import numpy as np

from .expectations import ExpectationSource
from .paulis import decode

# Real single-site matrices I, X, Ỹ = -iY, Z, as (row-flip, row-sign): O[p', p] = sign[p'] if p == p' ^ flip.
_FLIP = np.array([0, 1, 1, 0])
_SIGN = np.array([[1, 1], [1, 1], [-1, 1], [1, -1]], float)
_RE_IPOW = np.array([1.0, 0.0, -1.0, 0.0])  # Re(i**k)

DEFAULT_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))),
                           "results", "tn")


# ------------------------------------------------------------------ Hamiltonian -> gates
def _split_terms(terms, n: int):
    """Diagonal terms ``[(sites, coeff)]`` (Z-strings of span <= 3) and X-field coefficients."""
    diag, hx = [], np.zeros(n)
    for d, c in terms:
        d = np.asarray(d)
        if d.shape != (n,):
            raise ValueError("term has the wrong number of sites")
        sup = np.flatnonzero(d)
        if len(sup) == 0:
            continue
        if np.all(d[sup] == 3) and sup[-1] - sup[0] <= 2:
            diag.append((sup, float(c)))
        elif len(sup) == 1 and d[sup[0]] == 1:
            hx[sup[0]] += float(c)
        else:
            raise ValueError("tn supports Z-strings within 3 consecutive sites plus X fields only")
    return diag, hx


def _strang_mpo_tensors(diag, hx, n: int, t: float) -> list[np.ndarray]:
    """W tensors ``(wL, wR, p, p*)`` of ``exp(-t H_X/2) exp(-t H_Z) exp(-t H_X/2)`` on the
    physical qubits. Bond ``i|i+1`` carries the bits ``(b_{i-1}, b_i)``."""
    right = [[] for _ in range(n)]
    for sup, c in diag:
        right[sup[-1]].append((sup, c))
    Ws = []
    for i in range(n):
        w = np.zeros((2, 2, 2))  # (b_{i-2}, b_{i-1}, b_i)
        for a in range(2):
            for b in range(2):
                for cbit in range(2):
                    bits = {i - 2: a, i - 1: b, i: cbit}
                    e = sum(c * np.prod([1 - 2 * bits[s] for s in sup]) for sup, c in right[i])
                    w[a, b, cbit] = math.exp(-t * e)
        W = np.zeros((4, 4, 2, 2))
        for a in range(2):
            for b in range(2):
                for cbit in range(2):
                    W[2 * a + b, 2 * b + cbit, cbit, cbit] = w[a, b, cbit]
        if i == 0:
            W = W[:1]
        if i == n - 1:
            W = W.sum(1, keepdims=True)
        x = -t / 2 * hx[i]
        G = np.array([[math.cosh(x), math.sinh(x)], [math.sinh(x), math.cosh(x)]])
        W = np.einsum("ps,lrst,tu->lrpu", G, W, G)
        Ws.append(np.einsum("lrpu,qv->lrpquv", W, np.eye(2)).reshape(W.shape[0], W.shape[1], 4, 4))
    return Ws


def _suzuki_weights(order: int) -> list[float]:
    """Strang-stage fractions of one step: symmetric Suzuki fractal of the given even order."""
    if order == 2:
        return [1.0]
    if order % 2 or order < 2:
        raise ValueError("order must be 2, 4, 6, ...")
    k = order // 2 - 1  # recursion level giving this order
    p = 1.0 / (4.0 - 4.0 ** (1.0 / (2 * k + 1)))
    inner = _suzuki_weights(order - 2)
    return [w * s for s in (p, p, 1 - 4 * p, p, p) for w in inner]


def purified_gibbs(terms, n: int, beta: float, chi: int, dt: float = 0.05, order: int = 4,
                   svd_min: float = 1e-15, verbose: bool = False) -> "MPSExpectations":
    """Purified Gibbs state ``exp(-beta H)/Z`` by imaginary-time evolution of the Bell-pair
    product state to ``beta/2`` (see the module docstring). ``dt`` is rounded down so that
    ``beta/2`` is an integer number of steps."""
    from tenpy.linalg import np_conserved as npc
    from tenpy.networks.mpo import MPO
    from tenpy.networks.mps import MPS
    from tenpy.networks.site import Site

    diag, hx = _split_terms(terms, n)
    t0 = time.time()
    leg = npc.LegCharge.from_trivial(4)
    sites = [Site(leg) for _ in range(n)]
    bell = np.array([1.0, 0.0, 0.0, 1.0]) / math.sqrt(2)
    psi = MPS.from_product_state(sites, [bell] * n, bc="finite", dtype=np.float64,
                                unit_cell_width=n)
    tau = beta / 2
    nsteps = max(1, math.ceil(tau / dt - 1e-12))
    h = tau / nsteps
    weights = _suzuki_weights(order)
    mpos = {}
    for w in set(weights):
        Ws = _strang_mpo_tensors(diag, hx, n, w * h)
        Wnpc = []
        for W in Ws:
            legs = [npc.LegCharge.from_trivial(W.shape[0]), npc.LegCharge.from_trivial(W.shape[1]).conj(),
                    leg, leg.conj()]
            Wnpc.append(npc.Array.from_ndarray(W, legs, labels=["wL", "wR", "p", "p*"]))
        mpos[w] = MPO(sites, Wnpc, bc="finite", IdL=0, IdR=0, mps_unit_cell_width=n)
    opts = dict(compression_method="SVD",
                trunc_params=dict(chi_max=int(chi), svd_min=svd_min, trunc_cut=None))
    eps = 0.0
    for s in range(nsteps):
        for w in weights:
            err = mpos[w].apply(psi, opts)
            eps += err.eps
        if verbose:
            print(f"  step {s + 1}/{nsteps}: chi={max(psi.chi)} trunc={eps:.2e} "
                  f"({time.time() - t0:.1f}s)", flush=True)
    Bs = [psi.get_B(i, "B").to_ndarray() for i in range(n)]
    S = [np.asarray(psi.get_SL(i)) for i in range(n)] + [np.ones(1)]
    info = dict(n=n, beta=float(beta), chi=int(chi), dt=float(h), order=int(order), nsteps=nsteps,
                svd_min=svd_min, trunc_err=float(eps), max_chi=int(max(psi.chi)),
                build_time=time.time() - t0, terms_hash=terms_hash(terms))
    return MPSExpectations(Bs, S, info)


def terms_hash(terms) -> str:
    h = hashlib.sha1()
    for d, c in terms:
        h.update(np.asarray(d, np.int8).tobytes())
        h.update(np.float64(c).tobytes())
    return h.hexdigest()[:16]


def gibbs_mps(terms, n: int, beta: float, chi: int, dt: float = 0.05, order: int = 4,
              name: str = "model", directory: str | None = None, verbose: bool = False,
              **kw) -> "MPSExpectations":
    """:func:`purified_gibbs`, stored as ``<directory>/<name>_n<n>_b<beta>_chi<chi>_dt<dt>_o<order>.npz``
    and loaded from there when it exists (the term hash is checked)."""
    directory = DEFAULT_DIR if directory is None else directory
    path = os.path.join(directory, f"{name}_n{n}_b{beta:g}_chi{chi}_dt{dt:g}_o{order}.npz")
    if os.path.exists(path):
        src = MPSExpectations.load(path)
        if src.info.get("terms_hash") != terms_hash(terms):
            raise ValueError(f"{path} was built for different terms")
        return src
    src = purified_gibbs(terms, n, beta, chi, dt, order, verbose=verbose, **kw)
    os.makedirs(directory, exist_ok=True)
    src.save(path)
    return src


# ------------------------------------------------------------------ evaluation
class MPSExpectations(ExpectationSource):
    """Exact (up to the MPS error) ``<P>`` from a real purified MPS in right-canonical form.

    ``Bs[i]``: tensors ``(chiL, 4, chiR)`` with the leg ``4 = (p, q)``; ``S[i]``: Schmidt values
    on the bond left of site ``i`` (``S[n] = [1]``)."""

    def __init__(self, Bs, S, info: dict | None = None, window_cache_max: int = 10,
                 window_tol: float = 1e-22, batch: int = 200_000):
        self.n = len(Bs)
        self.B = [np.ascontiguousarray(np.asarray(B, float).reshape(B.shape[0], 2, 2, B.shape[-1]))
                  for B in Bs]
        self.S = [np.asarray(s, float) for s in S]
        self.S2 = [s ** 2 / (s ** 2).sum() for s in self.S]
        self.info = dict(info or {})
        self.window_cache_max = window_cache_max
        self.window_tol = window_tol
        self.batch = batch
        self._cache: dict = {}
        self._rdm_cache: dict = {}

    # ----- persistence -----
    def save(self, path: str):
        arrs = {f"B{i}": B.reshape(B.shape[0], 4, B.shape[-1]) for i, B in enumerate(self.B)}
        arrs.update({f"S{i}": s for i, s in enumerate(self.S)})
        np.savez(path, info=json.dumps(self.info), **arrs)

    @classmethod
    def load(cls, path: str) -> "MPSExpectations":
        with np.load(path) as f:
            info = json.loads(str(f["info"]))
            n = info["n"]
            return cls([f[f"B{i}"] for i in range(n)], [f[f"S{i}"] for i in range(n + 1)], info)

    # ----- transfer steps (batched over environments, one op digit per environment) -----
    def _left(self, L: np.ndarray, j: int, digs: np.ndarray) -> np.ndarray:
        """``L`` (m, chi_j, chi_j) [ket, bra] at bond j -> bond j+1 through site j with ops ``digs``."""
        B = self.B[j]
        cl, cr = B.shape[0], B.shape[3]
        X = np.matmul(np.swapaxes(L, 1, 2), B.reshape(cl, 4 * cr)).reshape(-1, cl, 2, 2 * cr)
        ud = np.unique(digs)
        if len(ud) == 1 and ud[0] == 0:
            X2 = X
        else:
            X2 = np.empty_like(X)
            for d in ud:
                sel = np.flatnonzero(digs == d)
                f, s = _FLIP[d], _SIGN[d]
                X2[sel, :, 0] = s[0] * X[sel, :, f]
                X2[sel, :, 1] = s[1] * X[sel, :, 1 ^ f]
        return np.matmul(np.swapaxes(X2.reshape(-1, 4 * cl, cr), 1, 2), B.reshape(4 * cl, cr))

    def _right(self, R: np.ndarray, j: int, digs: np.ndarray) -> np.ndarray:
        """``R`` (m, chi_{j+1}, chi_{j+1}) [ket, bra] at bond j+1 -> bond j through site j."""
        B = self.B[j]
        cl, cr = B.shape[0], B.shape[3]
        # Y[m, a', p', q, b] = sum_b' B[a', p', q, b'] R[m, b, b']
        Y = np.matmul(B.reshape(4 * cl, cr), np.swapaxes(R, 1, 2)).reshape(-1, cl, 2, 2 * cr)
        # Y2[.., p, ..] = sum_p' O[p', p] Y[.., p', ..]  (O[p', p] = sign[p'] if p == p' ^ f)
        ud = np.unique(digs)
        if len(ud) == 1 and ud[0] == 0:
            Y2 = Y
        else:
            Y2 = np.empty_like(Y)
            for d in ud:
                sel = np.flatnonzero(digs == d)
                f, s = _FLIP[d], _SIGN[d]
                Y2[sel, :, f] = s[0] * Y[sel, :, 0]
                Y2[sel, :, 1 ^ f] = s[1] * Y[sel, :, 1]
        # R'[a, a'] = sum_{p q b} B[a, p, q, b] Y2[a', p, q, b]
        return np.matmul(B.reshape(cl, 4 * cr), np.swapaxes(Y2.reshape(-1, cl, 4 * cr), 1, 2))

    def _left_parts(self, l: int, D: np.ndarray) -> np.ndarray:
        """Environments at bond ``l + w`` after the strings ``D`` (m, w) on sites ``l..l+w-1``."""
        m, w = D.shape
        L = np.diag(self.S2[l])[None]
        idx = np.zeros(m, np.int64)  # row of L for each string's current prefix
        for t in range(w):
            pre, inv = np.unique(np.column_stack([idx, D[:, t]]), axis=0, return_inverse=True)
            L = self._left(L[pre[:, 0]], l + t, pre[:, 1])
            idx = inv.reshape(-1)
        return L[idx]

    def _right_parts(self, c: int, D: np.ndarray) -> np.ndarray:
        """Environments at bond ``c`` from the strings ``D`` (m, w) on sites ``c..c+w-1``
        (identity to the right)."""
        m, w = D.shape
        R = np.eye(len(self.S[c + w]))[None]
        idx = np.zeros(m, np.int64)
        for t in range(w - 1, -1, -1):
            pre, inv = np.unique(np.column_stack([idx, D[:, t]]), axis=0, return_inverse=True)
            R = self._right(R[pre[:, 0]], c + t, pre[:, 1])
            idx = inv.reshape(-1)
        return R[idx]

    def evaluate(self, digits: np.ndarray, mem_bytes: float = 2e8) -> np.ndarray:
        """``<P>`` for distinct strings ``digits`` (m, n), no caching. See the module docstring."""
        D = np.asarray(digits, np.int8)
        m, n = D.shape
        out = np.zeros(m)
        nz = D != 0
        ny = (D == 2).sum(1)
        phase = _RE_IPOW[ny % 4]
        has = nz.any(1)
        out[~has] = 1.0
        todo = np.flatnonzero(has & (phase != 0))
        if len(todo) == 0:
            return out
        # cut each string at its largest identity gap
        last = n - 1 - np.argmax(nz[:, ::-1], 1)
        # (vectorised): gap[i, s] = s - previous support site, for support sites s
        sites = np.arange(n, dtype=np.int16)
        pm = np.maximum.accumulate(np.where(nz, sites, np.int16(-1)), axis=1)
        prev = np.concatenate([-np.ones((m, 1), np.int16), pm[:, :-1]], 1)
        gap = np.where(nz & (prev >= 0), sites - prev, np.int16(0))
        js = np.argmax(gap, 1)
        split = gap[np.arange(m), js] > 1
        cut = np.where(split, js, last + 1).astype(np.int64)                    # bond where the parts meet
        lend = np.where(split, prev[np.arange(m), js] + 1, last + 1).astype(np.int64)  # after the left part
        del pm, prev, gap
        # left parts: unique (lend, digits before lend)
        Dl = np.where(sites[None, :] < lend[todo, None], D[todo], 0).astype(np.int16)
        ul, lid = np.unique(np.column_stack([lend[todo], Dl]), axis=0, return_inverse=True)
        lid = lid.reshape(-1)
        lfirst = np.argmax(ul[:, 1:] != 0, 1)
        lparts = [(int(lfirst[u]), int(ul[u, 0]), ul[u, 1 + lfirst[u]:1 + ul[u, 0]].astype(np.int8).tobytes())
                  for u in range(len(ul))]
        llast_cut = np.zeros(len(lparts), np.int64)
        np.maximum.at(llast_cut, lid, cut[todo])
        by_end: dict[int, list[int]] = {}
        for u, (a, e, _) in enumerate(lparts):
            by_end.setdefault(e, []).append(u)
        order = np.argsort(cut[todo], kind="stable")
        cs, starts = np.unique(cut[todo][order], return_index=True)
        by_cut = {int(c0): order[s0:e0] for c0, s0, e0 in zip(cs, starts, list(starts[1:]) + [len(order)])}
        active_ids = np.zeros(0, np.int64)
        active = None
        for c in range(n + 1):
            new = by_end.get(c, [])
            if new:
                groups: dict[int, list[int]] = {}
                for u in new:
                    groups.setdefault(lparts[u][0], []).append(u)
                envs, ids = [], []
                for a, us in groups.items():
                    Dl = np.array([np.frombuffer(lparts[u][2], np.int8) for u in us])
                    envs.append(self._left_parts(a, Dl))
                    ids.extend(us)
                envs = np.concatenate(envs)
                active = envs if active is None or len(active_ids) == 0 else np.concatenate([active, envs])
                active_ids = np.concatenate([active_ids, ids])
            ts = by_cut.get(c, [])
            if len(ts):
                pos = -np.ones(len(lparts), np.int64)
                pos[active_ids] = np.arange(len(active_ids))
                rows = todo[ts]
                rlast = last[rows]
                empty = rlast < c
                # strings without right part: trace of the left environment
                if empty.any():
                    Ls = active[pos[lid[ts[empty]]]]
                    out[rows[empty]] = np.trace(Ls, axis1=1, axis2=2)
                ne = np.flatnonzero(~empty)
                if len(ne):
                    # right parts grouped by their last site
                    chunk = max(1, int(mem_bytes // (8 * len(self.S[c]) ** 2)))
                    for r in np.unique(rlast[ne]):
                        sel = ne[rlast[ne] == r]
                        Dr = D[rows[sel], c:r + 1]
                        ur, inv = np.unique(Dr, axis=0, return_inverse=True)
                        inv = inv.reshape(-1)
                        for s0 in range(0, len(ur), chunk):
                            Rs = self._right_parts(c, ur[s0:s0 + chunk])
                            pp = np.flatnonzero((inv >= s0) & (inv < s0 + chunk))
                            for q0 in range(0, len(pp), chunk):
                                pq = pp[q0:q0 + chunk]
                                qq = sel[pq]
                                Ls = active[pos[lid[ts[qq]]]]
                                out[rows[qq]] = np.einsum("mab,mab->m", Ls, Rs[inv[pq] - s0])
            if c < n and len(active_ids):
                keep = llast_cut[active_ids] > c
                active_ids, active = active_ids[keep], active[keep]
                if len(active_ids):
                    active = self._left(active, c, np.zeros(len(active_ids), np.int64))
        return out * phase

    def _values(self, keys):
        flat = keys.reshape(-1)
        uk, inv = np.unique(flat, return_inverse=True)
        ul = uk.tolist()
        miss = [i for i, k in enumerate(ul) if k not in self._cache]
        for s0 in range(0, len(miss), self.batch):  # batches bound the memory of evaluate
            mb = miss[s0:s0 + self.batch]
            vals = self.evaluate(decode(uk[mb], self.n))
            self._cache.update(zip([ul[i] for i in mb], vals.tolist()))
        return np.array([self._cache[k] for k in ul])[inv.reshape(-1)]

    # ----- windows -----
    def _kept(self, bond: int) -> int:
        """Schmidt states kept on ``bond`` for window matrices: the discarded weight is at most
        ``window_tol`` (projecting on them changes window expectation values by at most
        ``2 sqrt(window_tol)`` per bond)."""
        w = self.S2[bond]
        tail = np.cumsum(w[::-1])[::-1]  # tail[k] = weight of states k, k+1, ...
        return max(1, int(np.searchsorted(-tail, -self.window_tol, side="right")))

    def _Bk(self, j: int, k: dict) -> np.ndarray:
        return self.B[j][:k[j], :, :, :k[j + 1]]

    def _open_left(self, lo: int, w: int, k: dict) -> np.ndarray:
        """E[P, P', b, b'] (2**w, 2**w, chi, chi) on sites lo..lo+w-1 with S**2 on bond lo."""
        E = np.diag(self.S2[lo][:k[lo]])[None, None]
        for j in range(lo, lo + w):
            B = self._Bk(j, k)
            cr = B.shape[3]
            N = E.shape[0]
            X = np.tensordot(E, B, axes=([2], [0]))           # (N, N', a', p, q, b)
            Y = np.tensordot(X, B, axes=([2, 4], [0, 2]))     # (N, N', p, b, p', b')
            E = Y.transpose(0, 2, 1, 4, 3, 5).reshape(2 * N, 2 * N, cr, cr)
        return E

    def _open_right(self, lo: int, w: int, k: dict) -> np.ndarray:
        """F[P, P', b, b'] on sites lo..lo+w-1, identity on bond lo+w, environment at bond lo."""
        F = np.eye(k[lo + w])[None, None]
        for j in range(lo + w - 1, lo - 1, -1):
            B = self._Bk(j, k)
            N = F.shape[0]
            X = np.tensordot(B, F, axes=([3], [2]))           # (a, p, q, N, N', b')
            Y = np.tensordot(X, B, axes=([2, 5], [2, 3]))     # (a, p, N, N', a', p')
            F = Y.transpose(1, 2, 5, 3, 0, 4).reshape(2 * N, 2 * N, B.shape[0], B.shape[0])
        return F

    def window_rdm(self, lo: int, W: int) -> np.ndarray:
        """Reduced density matrix (real, 2**W x 2**W) on sites lo..lo+W-1, site lo most significant.
        Schmidt states of weight below ``window_tol`` are dropped inside the window (see
        :meth:`_kept`); this keeps W = 13 windows affordable at large chi."""
        key = (lo, W)
        if key in self._rdm_cache:
            return self._rdm_cache[key]
        wl = W // 2
        wr = W - wl
        k = {b: self._kept(b) for b in range(lo, lo + W + 1)}
        EL = self._open_left(lo, wl, k)
        ER = self._open_right(lo + wl, wr, k)
        NL, NR = 2 ** wl, 2 ** wr
        c = EL.shape[2]
        EL = EL.reshape(NL * NL, c * c)
        ER = ER.reshape(NR * NR, c * c)
        rho = np.empty((NL, NR, NL, NR))
        step = max(1, int(2e8 // (8 * NL * NR * NR)))
        for s in range(0, NL, step):
            blk = (EL[s * NL:(s + step) * NL] @ ER.T).reshape(-1, NL, NR, NR)
            rho[s:s + step] = blk.transpose(0, 2, 1, 3)
        rho = rho.reshape(NL * NR, NL * NR)
        rho = 0.5 * (rho + rho.T)
        rho /= np.trace(rho)
        if W <= self.window_cache_max:
            self._rdm_cache[key] = rho
        return rho

    def window_values(self, lo: int, W: int) -> np.ndarray:
        """``<P>`` for all ``4**W`` strings on sites lo..lo+W-1, in window-key order."""
        return pauli_values_real(self.window_rdm(lo, W))


def pauli_values_real(rho: np.ndarray) -> np.ndarray:
    """``tr(rho P)`` for all Pauli strings P on the qubits of a real symmetric ``rho`` (first qubit
    most significant), using real arithmetic (odd numbers of Y give 0)."""
    W = int(round(math.log2(rho.shape[0])))
    sig = np.array([np.eye(2), [[0, 1], [1, 0]], [[0, -1], [1, 0]], [[1, 0], [0, -1]]], float)
    X = rho.reshape(1, 2 ** W, 2 ** W)
    for _ in range(W):
        m, Dd = X.shape[0], X.shape[1] // 2
        X = np.einsum("qrace,scr->qsae", X.reshape(m, 2, Dd, 2, Dd), sig, optimize=True).reshape(m * 4, Dd, Dd)
    t = X.reshape(-1)
    ny = np.zeros(1, np.int8)
    for _ in range(W):
        ny = np.add.outer(ny, np.array([0, 0, 1, 0], np.int8)).reshape(-1)
    t *= _RE_IPOW[ny % 4]
    return t
