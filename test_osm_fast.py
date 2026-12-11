"""Fast (Pauli-structured) Direction vs dense reference: loss and gradient must agree."""
import numpy as np, time
from eeb import tfim_terms, dense_from_terms, gibbs, geometrically_local
from osm import Direction, DirectionDense
from sweep_dis import disordered_terms
n = 8
for name, terms, kv in [("clean", tfim_terms(n, 1.0), 2), ("dis", disordered_terms(n)[0], 3)]:
    rho = gibbs(dense_from_terms(n, terms), 2.0); V = geometrically_local(n, kv)
    th = np.random.default_rng(1).standard_normal(len(V))
    for d in (1, 2, 3):
        for m, a in [(0, 1), (4, 3), (7, 1)]:
            A, B = Direction(rho, n, m, a, V, d), DirectionDense(rho, n, m, a, V, d)
            t0 = time.time(); l1, g1 = A.loss_grad(th); t1 = time.time() - t0
            t0 = time.time(); l2, g2 = B.loss_grad(th); t2 = time.time() - t0
            print(f"{name} d={d} m={m} W={A.W} dL={abs(l1-l2)/abs(l2):.1e} dg={np.abs(g1-g2).max()/np.abs(g2).max():.1e}  fast {t1:.3f}s dense {t2:.3f}s")
