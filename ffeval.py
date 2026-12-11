"""Pauli-expectation evaluator for the open-chain TFIM Gibbs state via free fermions.
Valid for any string whose support is the union of two pieces, each within a window of w sites
(here: a perturbing op (extent<=k) times an op of extent <= k+1, so w = k+1)."""
import numpy as np
from ff import TFIMGibbs

class FFEvaluator:
    def __init__(self, n, g, beta, w):
        self.n, self.w = n, w
        self.gs = TFIMGibbs(n, g, beta)
        self.cache = {}
        self.pow4 = 4 ** np.arange(2 * w + 2, dtype=np.int64)

    def table(self, key):
        t = self.cache.get(key)
        if t is None:
            kind, a, b = key
            t = self.gs.contiguous_table(a, b) if kind == 0 else self.gs.glued_table(a, self.w, b, self.w)
            self.cache[key] = t
        return t

    def __call__(self, dig):
        shp = dig.shape[:-1]
        d = dig.reshape(-1, self.n)
        out = np.ones(len(d), complex)
        nz = d != 0
        has = nz.any(1)
        L = np.argmax(nz, 1)
        R = self.n - 1 - np.argmax(nz[:, ::-1], 1)
        span = R - L + 1
        w = self.w
        cont = has & (span <= 2 * w)
        glued = has & ~cont
        # contiguous: window [L, L+len) with len = min(2w, n-L) (fixed per L to share tables)
        if cont.any():
            idx = np.nonzero(cont)[0]
            Lc = L[idx]
            for l0 in np.unique(Lc):
                sel = idx[Lc == l0]
                ln = min(2 * w, self.n - l0)
                tab = self.table((0, int(l0), ln))
                code = d[sel, l0:l0 + ln] @ self.pow4[:ln]
                out[sel] = tab[code]
        if glued.any():
            idx = np.nonzero(glued)[0]
            S0 = R[idx] - w + 1
            keys = L[idx] * self.n + S0
            for kk in np.unique(keys):
                sel = idx[keys == kk]
                f0, s0 = divmod(int(kk), self.n)
                tab = self.table((1, f0, s0))
                ds = d[sel]
                assert not (ds[:, f0 + w:s0] != 0).any()
                code = ds[:, f0:f0 + w] @ self.pow4[:w] + (4 ** w) * (ds[:, s0:s0 + w] @ self.pow4[:w])
                out[sel] = tab[code]
        return out.reshape(shp)
