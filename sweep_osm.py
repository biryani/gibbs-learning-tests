"""Operator score matching on the same n=12 problems as the SDP runs (exact Gibbs states, T absorbed).
usage: sweep_osm.py {clean|dis} dmax betas outfile
  clean: critical TFIM g=1, variational set = geometrically 2-local Paulis (as in sweep.py)
  dis:   disordered NNN chain (seed 7), variational set = geometrically 3-local Paulis (as in sweep_dis.py)
Matched operator size: strings in D^(d)H have span <= 1 + d*(s-1), s = span of the variational terms,
so k = d+1 (clean) and k = 2d+1 (dis)."""
import numpy as np, sys, json, time
from eeb import tfim_terms, dense_from_terms, gibbs, geometrically_local
from osm import OSM

model, dmax = sys.argv[1], int(sys.argv[2])
betas = [float(b) for b in sys.argv[3].split(",")]
outf = sys.argv[4]
n = 12
if model == "clean":
    terms, kv = tfim_terms(n, 1.0), 2
else:
    from sweep_dis import disordered_terms
    terms, kv = disordered_terms(n)[0], 3
V = geometrically_local(n, kv)
codes = {tuple(d): c for d, c in terms}
u = np.array([codes.get(tuple(d), 0.0) for d in V])
Hd = dense_from_terms(n, terms)
res = []
for beta in betas:
    rho = gibbs(Hd, beta); truth = beta * u
    th = np.zeros(len(V))
    for d in range(1, dmax + 1):
        t0 = time.time()
        P = OSM(rho, n, V, d)
        solve = P.solve_lbfgs if P.Wmax >= 9 else P.solve
        th, info = solve(th)
        o = dict(model=model, n=n, beta=beta, d=d, k_match=1 + d * (kv - 1), nV=len(V), n_dirs=len(P.dirs),
                 Wmax=int(P.Wmax), mat_dim=int(2 ** P.Wmax), linf=float(np.abs(th - truth).max()), **info)
        if d > 1:   # diagnostic: is there a lower minimum near the truth?
            th2, info2 = solve(truth.copy())
            o.update(loss_from_truth=info2["loss"], linf_from_truth=float(np.abs(th2 - truth).max()))
        o["time"] = time.time() - t0
        res.append(o)
        print(f"{model} beta={beta:4.1f} d={d} k={o['k_match']} W={P.Wmax} Linf={o['linf']:.3e} loss={o['loss']:.10e} "
              f"grad={o['grad']:.1e} hmin={o['hess_min']:.1e} it={o['iters']}"
              + (f" | from truth: Linf={o['linf_from_truth']:.3e} loss={o['loss_from_truth']:.10e}" if d > 1 else "")
              + f" t={o['time']:.0f}s", flush=True)
        json.dump(res, open(outf, "w"), indent=1)
