"""Expectation values of Pauli strings in a state, exact or estimated from finite shots.

Every source is a callable: ``source(digits)`` with ``digits`` of shape ``(..., n)`` (or a label
string) returns the real expectation values with shape ``(...)``. That is the calling convention
of the ``ev`` callable used by the old ``eeb.EEBProblem``, so a source can be passed there as ``T``.

Phases of operator products (e.g. ``a_i a_j = i**e P``) are the caller's business: sources only
ever see Hermitian Pauli strings ``P``.
"""
from __future__ import annotations

import numpy as np
from scipy.special import ndtri
from scipy.stats import binom

from .paulis import as_digits, encode, is_identity_key, key_words

_MASK64 = np.uint64(0xFFFFFFFFFFFFFFFF)


def _dense_rho(rho, check: bool = True, atol: float = 1e-10) -> np.ndarray:
    R = rho.full() if hasattr(rho, "full") else np.asarray(rho)
    if R.ndim != 2 or R.shape[0] != R.shape[1]:
        raise ValueError("density matrix must be square")
    n = int(round(np.log2(R.shape[0])))
    if 2 ** n != R.shape[0]:
        raise ValueError("density matrix dimension must be a power of 2")
    if np.iscomplexobj(R) and np.abs(R.imag).max() == 0:
        R = R.real
    if check:
        if abs(np.trace(R) - 1) > atol:
            raise ValueError(f"trace(rho) = {np.trace(R)}, expected 1")
        # Hermiticity on a sample of rows keeps the check O(2**n * rows) for big matrices.
        rows = np.arange(0, R.shape[0], max(1, R.shape[0] // 64))
        if np.abs(R[rows] - R[:, rows].conj().T).max() > atol:
            raise ValueError("rho is not Hermitian")
    return R


def _popcount_parity(x: np.ndarray) -> np.ndarray:
    """Parity of the number of set bits of non-negative int64 values."""
    if hasattr(np, "bitwise_count"):
        return (np.bitwise_count(x) & 1).astype(np.int64)
    p = np.zeros_like(x)
    y = x.copy()
    while y.any():
        p ^= y & 1
        y >>= 1
    return p


class ExpectationSource:
    """Base class: ``n`` qubits, ``__call__(digits) -> real ndarray``."""

    n: int

    def __call__(self, digits) -> np.ndarray:
        d = as_digits(digits)
        if d.shape[-1] != self.n:
            raise ValueError(f"strings have {d.shape[-1]} sites, source has {self.n}")
        shape = d.shape[:-1]
        keys = encode(d.reshape(-1, self.n))
        return self._values(keys).reshape(shape)

    def _values(self, keys: np.ndarray) -> np.ndarray:  # pragma: no cover - abstract
        raise NotImplementedError

    def window_values(self, lo: int, W: int) -> np.ndarray:
        """``<P>`` for all ``4**W`` strings on sites ``lo .. lo+W-1`` in the order of
        :func:`window_strings`. Sources with a faster route (e.g. an MPS) override this."""
        return self(window_strings(self.n, lo, W))


class ExactExpectations(ExpectationSource):
    """Exact ``tr(rho P)`` from a dense density matrix (ndarray or ``qutip.Qobj``).

    ``method``:
      * ``"table"``: the full table of all ``4**n`` values via a fast Pauli transform, built on
        first use (``8 * 4**n`` bytes: 134 MB at n = 12);
      * ``"direct"``: each requested string in O(2**n), cached; for n >= 13;
      * ``"auto"`` (default): table for n <= 12, direct otherwise.
    """

    def __init__(self, rho, method: str = "auto", check: bool = True, chunk_elems: int = 1 << 24):
        self.rho = _dense_rho(rho, check)
        self.n = int(round(np.log2(self.rho.shape[0])))
        if method == "auto":
            method = "table" if self.n <= 12 else "direct"
        if method not in ("table", "direct"):
            raise ValueError(f"unknown method {method!r}")
        self.method = method
        self.chunk_elems = chunk_elems
        self._table = None
        self._cache: dict[int, float] = {}

    # ----- full table -----
    @property
    def table(self) -> np.ndarray:
        """``table[encode(P)] = tr(rho P)`` for all ``4**n`` strings."""
        if self._table is None:
            self._table = self._pauli_table()
        return self._table

    def _pauli_table(self) -> np.ndarray:
        sig = np.array([np.eye(2), [[0, 1], [1, 0]], [[0, -1j], [1j, 0]], [[1, 0], [0, -1]]],
                       complex)
        n = self.n
        X = self.rho.reshape(1, 2 ** n, 2 ** n)
        for _ in range(n):
            m, D = X.shape[0], X.shape[1] // 2
            X = X.reshape(m, 2, D, 2, D)
            # tr over the leading qubit against each sigma_s: sum_{r,c} X[r, c] sigma_s[c, r]
            X = np.einsum("qrace,scr->qsae", X, sig, optimize=True).reshape(m * 4, D, D)
        return np.ascontiguousarray(X.reshape(-1).real)

    # ----- direct evaluation -----
    def _direct(self, keys: np.ndarray) -> np.ndarray:
        """``tr(rho P) = i**nY * sum_x (-1)**popcount(x & z) * rho[x, x ^ f]`` with
        ``P = i**nY X**f Z**z`` (site 0 = most significant bit)."""
        n = self.n
        digits = ((keys[:, None] // 4 ** np.arange(n - 1, -1, -1, dtype=np.int64)) % 4)
        bits = 2 ** np.arange(n - 1, -1, -1, dtype=np.int64)
        f = ((digits == 1) | (digits == 2)) @ bits
        z = ((digits == 2) | (digits == 3)) @ bits
        ny = (digits == 2).sum(1)
        x = np.arange(2 ** n, dtype=np.int64)
        out = np.empty(len(keys))
        step = max(1, self.chunk_elems // 2 ** n)
        for s in range(0, len(keys), step):
            sl = slice(s, s + step)
            cols = x[None, :] ^ f[sl, None]
            sign = 1 - 2 * _popcount_parity(x[None, :] & z[sl, None])
            val = (self.rho[x[None, :], cols] * sign).sum(1)
            out[sl] = (val * (1j) ** ny[sl]).real
        return out

    def _values(self, keys):
        if self.method == "table":
            return self.table[keys]
        uk, inv = np.unique(keys, return_inverse=True)
        missing = np.array([k for k in uk.tolist() if k not in self._cache], np.int64)
        if len(missing):
            self._cache.update(zip(missing.tolist(), self._direct(missing).tolist()))
        vals = np.array([self._cache[k] for k in uk.tolist()])
        return vals[inv.reshape(-1)]


def _splitmix64(x: np.ndarray) -> np.ndarray:
    x = (x + np.uint64(0x9E3779B97F4A7C15)) & _MASK64
    x = ((x ^ (x >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)) & _MASK64
    x = ((x ^ (x >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)) & _MASK64
    return x ^ (x >> np.uint64(31))


EXACT_BELOW = 100.0
"""``binomial_quantile`` inverts the exact binomial CDF where ``N p (1 - p) <= EXACT_BELOW``."""


def binomial_quantile(u: np.ndarray, N: int, p: np.ndarray) -> np.ndarray:
    """``F^{-1}(u)`` of ``Binomial(N, p)``, elementwise, with integer output.

    Exact (scipy's search) where ``N p (1 - p) <= EXACT_BELOW``; elsewhere the normal quantile
    with the first Cornish-Fisher (skewness) correction, ``X = Np + s (z + g (z^2 - 1) / 6)`` with
    ``s = sqrt(Np(1-p))``, ``g = (1 - 2p) / s``, rounded and clipped to ``[0, N]``. In that regime
    this matches the exact quantile to within about one count (tested), i.e. far below one
    standard deviation, and it is ~100x faster. Monotone in ``u``, so it is still a deterministic
    function of the per-string uniform."""
    u, p = np.broadcast_arrays(np.asarray(u, float), np.asarray(p, float))
    var = N * p * (1 - p)
    out = np.empty(u.shape)
    ex = var <= EXACT_BELOW
    if ex.any():
        out[ex] = binom.ppf(u[ex], N, p[ex])
    ap = ~ex
    if ap.any():
        s = np.sqrt(var[ap])
        z = ndtri(u[ap])
        g = (1 - 2 * p[ap]) / s
        out[ap] = np.clip(np.floor(N * p[ap] + s * (z + g * (z * z - 1) / 6) + 0.5), 0, N)
    return out


class SampledExpectations(ExpectationSource):
    """Estimates of ``<P>`` from ``shots`` i.i.d. single-setting measurements per string.

    Each distinct non-identity string ``P`` gets ``X ~ Binomial(shots, (1 + <P>) / 2)`` and the
    estimate ``2 X / shots - 1``; the identity is exactly 1. The draw is the inverse binomial CDF
    (:func:`binomial_quantile`) at a uniform variate obtained by hashing ``(seed, encode(P))``, so a string's value depends
    only on ``(seed, P, shots)``: never on the order, batching or repetition of requests. One
    ``SampledExpectations`` object is therefore one consistent experimental dataset.

    ``shots=None`` means infinitely many shots and returns the exact values.
    """

    def __init__(self, source: ExpectationSource, shots: int | None, seed: int = 0):
        if shots is not None and (int(shots) != shots or shots < 1):
            raise ValueError("shots must be a positive integer or None")
        self.source = source
        self.n = source.n
        self.shots = None if shots is None else int(shots)
        self.seed = int(seed)
        self._seed_hash = _splitmix64(np.array([self.seed], np.int64).view(np.uint64))[0]
        self._seen: list[np.ndarray] = []    # unique non-identity keys per request (deduped lazily)
        self._seen_n = 0

    def _uniform(self, keys: np.ndarray) -> np.ndarray:
        if keys.dtype.kind == "V":  # n > 31: fold the 64-bit words of the key
            w = key_words(keys)
            h = _splitmix64(w[..., 0] ^ self._seed_hash)
            for j in range(1, w.shape[-1]):
                h = _splitmix64(h ^ w[..., j])
        else:
            h = _splitmix64(keys.astype(np.uint64) ^ self._seed_hash)
        return ((h >> np.uint64(11)).astype(np.float64) + 0.5) * 2.0 ** -53

    def _noisy(self, keys, exact):
        ident = is_identity_key(keys)
        self._record(keys[~ident])
        if self.shots is None:
            return exact
        p = np.clip((1 + exact) / 2, 0.0, 1.0)
        X = binomial_quantile(self._uniform(keys), self.shots, p)
        est = 2 * X / self.shots - 1
        est[ident] = 1.0
        return est

    def _values(self, keys):
        return self._noisy(keys, self.source._values(keys))

    def window_values(self, lo: int, W: int) -> np.ndarray:
        """Noisy window values, identical to ``self(window_strings(n, lo, W))`` but using the
        source's fast window route."""
        return self._noisy(window_keys(self.n, lo, W), self.source.window_values(lo, W))

    # ----- error model and budget -----
    def exact(self, digits) -> np.ndarray:
        """The noiseless values from the underlying source."""
        return self.source(digits)

    def variance(self, digits) -> np.ndarray:
        """True variance ``(1 - <P>**2) / shots`` of each estimate (0 when ``shots`` is None)."""
        m = self.source(digits)
        return np.zeros_like(m) if self.shots is None else (1 - m ** 2) / self.shots

    def variance_hat(self, digits) -> np.ndarray:
        """Plug-in variance ``(1 - m_hat**2) / shots`` from the data alone."""
        m = self(digits)
        return np.zeros_like(m) if self.shots is None else (1 - m ** 2) / self.shots

    def _record(self, keys):
        self._seen.append(np.unique(keys))
        self._seen_n += len(self._seen[-1])
        if self._seen_n > 4 * max(1, len(self._seen[0])) and len(self._seen) > 8:
            self._seen = [np.unique(np.concatenate(self._seen))]
            self._seen_n = len(self._seen[0])

    def distinct_strings_used(self) -> int:
        """Number of distinct non-identity strings requested so far (measurement settings)."""
        if not self._seen:
            return 0
        self._seen = [np.unique(np.concatenate(self._seen))]
        self._seen_n = len(self._seen[0])
        return self._seen_n

    def total_shots(self) -> int | None:
        """Measurement budget so far: settings x shots (None for infinite shots)."""
        return None if self.shots is None else self.distinct_strings_used() * self.shots


_SIG = np.array([np.eye(2), [[0, 1], [1, 0]], [[0, -1j], [1j, 0]], [[1, 0], [0, -1]]], complex)


def window_strings(n: int, lo: int, W: int) -> np.ndarray:
    """All ``4**W`` strings supported on sites ``lo .. lo+W-1`` of an n-site chain, in the order
    of their window key (site ``lo`` most significant). Shape ``(4**W, n)``."""
    keys = np.arange(4 ** W, dtype=np.int64)
    dig = (keys[:, None] // 4 ** np.arange(W - 1, -1, -1, dtype=np.int64)) % 4
    out = np.zeros((4 ** W, n), np.int8)
    out[:, lo:lo + W] = dig
    return out


def window_keys(n: int, lo: int, W: int, chunk: int = 1 << 16) -> np.ndarray:
    """``encode(window_strings(n, lo, W))`` without building the ``(4**W, n)`` digit array."""
    if n <= 31:
        return np.arange(4 ** W, dtype=np.int64) * 4 ** (n - lo - W)
    parts = []
    for s in range(0, 4 ** W, chunk):
        keys = np.arange(s, min(4 ** W, s + chunk), dtype=np.int64)
        dig = np.zeros((len(keys), n), np.int8)
        dig[:, lo:lo + W] = (keys[:, None] // 4 ** np.arange(W - 1, -1, -1, dtype=np.int64)) % 4
        parts.append(encode(dig))
    return np.concatenate(parts)


def reduced_density_matrix(source: ExpectationSource, lo: int, W: int) -> np.ndarray:
    """``rho_W = 2**-W sum_P <P> P`` over all strings on sites ``lo .. lo+W-1``.

    For exact data this is the partial trace of rho. For sampled data it is the linear-inversion
    estimate from the same dataset the SDP uses (Hermitian with unit trace, but not necessarily
    positive semidefinite)."""
    if hasattr(source, "window_rdm"):  # exact sources that hold the window matrix directly
        return source.window_rdm(lo, W).astype(complex)
    if hasattr(source, "window_values"):
        vals = source.window_values(lo, W)
    else:
        vals = source(window_strings(source.n, lo, W))
    M = vals.astype(complex).reshape(4 ** (W - 1), 4, 1, 1)
    M = np.einsum("qsae,src->qrace", M, _SIG).reshape(4 ** (W - 1), 2, 2)
    for j in range(W - 1):
        m, D = M.shape[0] // 4, M.shape[1]
        M = np.einsum("qsae,src->qrace", M.reshape(m, 4, D, D), _SIG).reshape(m, 2 * D, 2 * D)
    return M[0] / 2 ** W
