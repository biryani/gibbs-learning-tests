"""OSM with Adam (paper-style first-order optimiser) vs the damped-Newton minimiser, clean critical TFIM n=12.
usage: adam_osm.py betas dmax steps lr outfile"""
import numpy as np, sys, json, time
from eeb import tfim_terms, dense_from_terms, gibbs, geometrically_local
from osm import OSM
betas = [float(b) for b in sys.argv[1].split(",")]; dmax = int(sys.argv[2])
steps = int(sys.argv[3]); lr = float(sys.argv[4]); outf = sys.argv[5]
n = 12; terms = tfim_terms(n, 1.0); V = geometrically_local(n, 2)
codes = {tuple(d): c for d, c in terms}; u = np.array([codes.get(tuple(d), 0.0) for d in V])
Hd = dense_from_terms(n, terms); res = []
for beta in betas:
    rho = gibbs(Hd, beta); truth = beta * u
    for d in range(1, dmax + 1):
        P = OSM(rho, n, V, d)
        t0 = time.time()
        th_n, info_n = P.solve(np.zeros(len(V)) if d == 1 else th_n, procs=4)   # Newton reference (continuation)
        tn = time.time() - t0; t0 = time.time()
        th_a, info_a = P.solve_adam(np.zeros(len(V)), lr=lr, steps=steps, log_every=max(1, steps // 20),
                                    ref=dict(err_truth=truth, err_newton=th_n))
        ta = time.time() - t0
        o = dict(beta=beta, d=d, k_match=d + 1, linf_newton=float(np.abs(th_n - truth).max()), loss_newton=info_n["loss"],
                 linf_adam=float(np.abs(th_a - truth).max()), adam_vs_newton=float(np.abs(th_a - th_n).max()),
                 loss_adam=info_a["loss"], grad_adam=info_a["grad"], steps=steps, lr=lr, t_newton=tn, t_adam=ta,
                 hist=info_a["hist"])
        res.append(o); json.dump(res, open(outf, "w"), indent=1)
        print(f"beta={beta} d={d} k={d+1}  Newton: Linf={o['linf_newton']:.3e} L={o['loss_newton']:.10e} ({tn:.0f}s) | "
              f"Adam({steps} steps, lr={lr}): Linf={o['linf_adam']:.3e} |θA-θN|∞={o['adam_vs_newton']:.1e} "
              f"L={o['loss_adam']:.10e} |g|={o['grad_adam']:.1e} ({ta:.0f}s)", flush=True)
