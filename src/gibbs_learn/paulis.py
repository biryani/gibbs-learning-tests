"""Pauli strings on n qubits and their algebra.

A Pauli string is an integer digit array of shape ``(n,)`` with 0 = I, 1 = X, 2 = Y, 3 = Z;
batches have shape ``(..., n)``. Site 0 is the leftmost tensor factor and the most significant
digit of the base-4 key returned by :func:`encode`.
"""
from __future__ import annotations

import numpy as np

LABELS = "IXYZ"
DTYPE = np.int8

# Single-site products: sigma_a sigma_b = i**PHASE[a, b] * sigma_{PRODUCT[a, b]}.
PRODUCT = np.zeros((4, 4), np.int64)
PHASE = np.zeros((4, 4), np.int64)
for _a in range(4):
    for _b in range(4):
        if _a == 0:
            PRODUCT[_a, _b] = _b
        elif _b == 0:
            PRODUCT[_a, _b] = _a
        elif _a == _b:
            PRODUCT[_a, _b] = 0
        else:
            PRODUCT[_a, _b] = 6 - _a - _b
            PHASE[_a, _b] = 1 if (_a, _b) in [(1, 2), (2, 3), (3, 1)] else 3
del _a, _b

IPOW = np.array([1, 1j, -1, -1j])
"""``IPOW[e] = i**e``; phases are returned as exponents in {0, 1, 2, 3}."""


def as_digits(p) -> np.ndarray:
    """Coerce a label string, a sequence of digits or a digit array to an integer array."""
    if isinstance(p, str):
        return from_label(p)
    a = np.asarray(p)
    if a.size and (a.min() < 0 or a.max() > 3):
        raise ValueError("Pauli digits must be in 0..3")
    return a.astype(DTYPE, copy=False)


def from_label(label: str) -> np.ndarray:
    """``"XIZY"`` -> ``array([1, 0, 3, 2])``."""
    try:
        return np.array([LABELS.index(c) for c in label.upper()], DTYPE)
    except ValueError:
        raise ValueError(f"invalid Pauli label {label!r}") from None


def to_label(digits) -> str:
    return "".join(LABELS[int(d)] for d in np.asarray(digits))


def _nwords(n: int) -> int:
    return (n + 31) // 32


def encode(digits) -> np.ndarray:
    """Key of each string (last axis), shape ``digits.shape[:-1]``.

    * ``n <= 31``: the base-4 integer (int64), site 0 most significant;
    * ``n > 31``: a fixed-width bytes key (numpy void dtype ``V{8 * ceil(n / 32)}``): the base-4
      number left-padded to a multiple of 32 digits, stored as big-endian 64-bit words. Keys sort
      bytewise in the same order as the numbers, work with ``np.unique``/``np.searchsorted``, and
      ``.tolist()`` gives hashable ``bytes``. The identity is the all-zero key
      (:func:`is_identity_key`)."""
    d = np.asarray(digits)
    n = d.shape[-1]
    if n <= 31:
        return d.astype(np.int64) @ (4 ** np.arange(n - 1, -1, -1, dtype=np.int64))
    nw = _nwords(n)
    shape = d.shape[:-1]
    d = d.reshape(-1, n)
    pad = 32 * nw - n
    words = np.zeros((len(d), nw), np.uint64)
    for j in range(n):  # Horner in uint64 (4**32 - 1 fits exactly), one digit column at a time
        w = (j + pad) // 32
        words[:, w] = (words[:, w] << np.uint64(2)) | d[:, j].astype(np.uint64)
    return np.ascontiguousarray(words.astype(">u8")).view(f"V{8 * nw}").reshape(shape)


def key_words(keys) -> np.ndarray:
    """Multi-word keys (n > 31) as native uint64 words, shape ``keys.shape + (nwords,)``."""
    k = np.ascontiguousarray(keys)
    nw = k.dtype.itemsize // 8
    return k.view(">u8").reshape(k.shape + (nw,)).astype(np.uint64)


def is_identity_key(keys) -> np.ndarray:
    """``True`` where the key is the identity string (either key representation)."""
    k = np.asarray(keys)
    if k.dtype.kind == "V":
        return ~key_words(k).any(-1)
    return k == 0


def decode(keys, n: int) -> np.ndarray:
    """Inverse of :func:`encode`."""
    if n > 31:
        w = key_words(np.asarray(keys))
        pad = 32 * w.shape[-1] - n
        out = np.empty(w.shape[:-1] + (n,), DTYPE)
        for j in range(n):
            out[..., j] = (w[..., (j + pad) // 32] >> np.uint64(62 - 2 * ((j + pad) % 32))) & np.uint64(3)
        return out
    k = np.asarray(keys, np.int64)[..., None]
    return ((k // 4 ** np.arange(n - 1, -1, -1, dtype=np.int64)) % 4).astype(DTYPE)


def weight(digits) -> np.ndarray:
    """Number of non-identity sites."""
    return (np.asarray(digits) != 0).sum(-1)


def support(digits) -> np.ndarray:
    """Sites where a single string acts non-trivially."""
    return np.flatnonzero(np.asarray(digits))


def span(digits) -> np.ndarray:
    """Width of the smallest contiguous window containing the support (0 for the identity)."""
    d = np.asarray(digits) != 0
    n = d.shape[-1]
    idx = np.arange(n)
    first = np.where(d, idx, n).min(-1)
    last = np.where(d, idx, -1).max(-1)
    return np.where(last >= 0, last - first + 1, 0)


def multiply(a, b) -> tuple[np.ndarray, np.ndarray]:
    """Product of broadcastable string batches: ``a b = i**phase * c``; returns ``(c, phase)``."""
    a, b = np.asarray(a), np.asarray(b)
    return PRODUCT[a, b].astype(DTYPE), PHASE[a, b].sum(-1) % 4


def anticommutes(a, b) -> np.ndarray:
    """True where the strings anticommute (odd number of sites with distinct non-identity Paulis)."""
    a, b = np.asarray(a), np.asarray(b)
    return (((a != 0) & (b != 0) & (a != b)).sum(-1) % 2).astype(bool)


def geometrically_local(n: int, k: int) -> np.ndarray:
    """All non-identity strings whose support fits in ``k`` consecutive sites, each listed once
    (ordered by leftmost site, then span, then digits). Shape ``(m, n)``."""
    out = []
    for x in range(n):
        for e in range(1, min(k, n - x) + 1):
            if e == 1:
                for a in (1, 2, 3):
                    d = np.zeros(n, DTYPE)
                    d[x] = a
                    out.append(d)
                continue
            mids = np.indices([4] * (e - 2)).reshape(e - 2, -1).T if e > 2 else np.zeros((1, 0), int)
            for a in (1, 2, 3):
                for b in (1, 2, 3):
                    for mid in mids:
                        d = np.zeros(n, DTYPE)
                        d[x], d[x + e - 1] = a, b
                        d[x + 1:x + e - 1] = mid
                        out.append(d)
    return np.array(out, DTYPE).reshape(-1, n)


def to_dense(digits) -> np.ndarray:
    """Dense ``2**n x 2**n`` matrix of one string (numpy only; fine for small n)."""
    sig = [np.eye(2), np.array([[0, 1], [1, 0]]), np.array([[0, -1j], [1j, 0]]), np.diag([1, -1])]
    out = np.ones((1, 1), complex)
    for d in np.asarray(digits):
        out = np.kron(out, sig[int(d)])
    return out


def to_qobj(digits):
    """The string as a QuTiP operator (reference and testing; not used on fast paths)."""
    import qutip

    ops = [qutip.qeye(2), qutip.sigmax(), qutip.sigmay(), qutip.sigmaz()]
    return qutip.tensor([ops[int(d)] for d in np.asarray(digits)])


def symmetric_strings(V: np.ndarray) -> np.ndarray:
    """Mask of strings allowed by the symmetries of a real Hamiltonian that commutes with the
    global spin flip prod X: an even number of Y (real) and an even number of Y or Z (commutes
    with prod X). For data with these symmetries the OSM / SDP minimiser has zero coefficients on
    all other strings."""
    V = np.asarray(V)
    ny = (V == 2).sum(axis=1)
    nyz = ny + (V == 3).sum(axis=1)
    return (ny % 2 == 0) & (nyz % 2 == 0)
