"""Convergence of the purified-MPS Gibbs data (src/gibbs_learn/tn.py): reference vs variants, on SDP
(k=2, kv=3) strings and OSM (d<=3, kv=3) windows.
Usage: tn_convergence.py ref.npz var1.npz [var2.npz ...] [--nK 3000] [--W 13] [--out res.json]"""
import argparse, json, time, resource
import numpy as np
from gibbs_learn.tn import MPSExpectations, pauli_values_real
from gibbs_learn.eeb import EEBData
from gibbs_learn.paulis import decode, geometrically_local
from gibbs_learn.osm import light_cone

ap = argparse.ArgumentParser()
ap.add_argument("ref"); ap.add_argument("var", nargs="+")
ap.add_argument("--nK", type=int, default=3000); ap.add_argument("--W", type=int, default=13)
ap.add_argument("--out", default=None)
a = ap.parse_args()
rss = lambda: resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6
ref = MPSExpectations.load(a.ref)
n = ref.n
vars_ = [MPSExpectations.load(p) for p in a.var]
res = {"ref": a.ref, "var": a.var, "n": n}
t0 = time.time()
data = EEBData(ref, k=2, kv=3)
tG = time.time() - t0
Gkeys = list(ref._cache.keys())
rng = np.random.default_rng(0)
idx = np.sort(rng.choice(len(data.e_alpha), min(a.nK, len(data.e_alpha)), replace=False))
t0 = time.time()
data._K_cols(idx)
tK = time.time() - t0
allkeys = list(ref._cache.keys())
print(f"n={n}: EEBData {tG:.1f}s ({len(Gkeys)} distinct G strings), K sample {len(idx)} terms {tK:.1f}s "
      f"-> {len(allkeys)} distinct strings, rss {rss():.2f}GB", flush=True)
keyarr = np.array(allkeys, dtype=f"V{len(allkeys[0])}") if isinstance(allkeys[0], bytes) else np.array(allkeys, np.int64)
D = decode(keyarr, n)
vref = np.array([ref._cache[k] for k in allkeys])
isG = np.zeros(len(allkeys), bool); isG[:len(Gkeys)] = True
for p, v in zip(a.var, vars_):
    t0 = time.time()
    vv = v.evaluate(D)
    d = np.abs(vv - vref)
    res[p] = dict(sdp_G=float(d[isG].max()), sdp_K=float(d[~isG].max()) if (~isG).any() else None, eval_time=time.time() - t0)
    print(f"  vs {p}: max|diff| G strings {d[isG].max():.2e}, K strings {d[~isG].max():.2e} ({time.time()-t0:.1f}s)", flush=True)
# OSM windows
V = geometrically_local(n, 3)
wins = sorted({light_cone(V, m, d) for m in range(n) for d in (1, 2, 3)})
W = a.W
los = sorted({max(0, min(lo, n - W)) for lo, hi in wins})
print(f"windows: {len(wins)} light cones for d<=3, covered by {len(los)} windows of W={W}", flush=True)
wmax = {p: 0.0 for p in a.var}
for lo in los:
    t0 = time.time()
    r0 = ref.window_rdm(lo, W)
    for p, v in zip(a.var, vars_):
        dv = np.abs(pauli_values_real(r0 - v.window_rdm(lo, W))).max()
        wmax[p] = max(wmax[p], float(dv))
    print(f"  lo={lo}: " + " ".join(f"{wmax[p]:.2e}" for p in a.var) + f" ({time.time()-t0:.1f}s, rss {rss():.2f}GB)", flush=True)
for p in a.var:
    res[p]["osm_windows"] = wmax[p]
res["W"] = W
print(json.dumps(res, indent=1))
if a.out:
    json.dump(res, open(a.out, "w"), indent=1)
