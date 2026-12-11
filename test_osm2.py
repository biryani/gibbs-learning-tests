"""OSM minimiser vs truncation depth d on a 6-site critical TFIM: error -> 0 as d grows."""
import numpy as np, time
from eeb import tfim_terms, dense_from_terms, gibbs, geometrically_local
from osm import OSM
n = 6
terms = tfim_terms(n, 1.0); Hd = dense_from_terms(n, terms)
V = geometrically_local(n, 2); codes = {tuple(d): c for d, c in terms}
u = np.array([codes.get(tuple(d), 0.0) for d in V])
for beta in (0.5,):
    rho = gibbs(Hd, beta); th = np.zeros(len(V))
    for d in (1, 2, 4):
        t0 = time.time(); P = OSM(rho, n, V, d)
        th, info = P.solve(th, verbose=False)
        print(f"beta={beta} d={d} Linf={np.abs(th-beta*u).max():.3e} loss={info['loss']:.6e} grad={info['grad']:.1e} hmin={info['hess_min']:.1e} t={time.time()-t0:.1f}s", flush=True)
