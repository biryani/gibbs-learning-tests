"""OSM with the exact score exp(-H_W) F exp(H_W) on windows of radius r (gibbs_learn/osm_window.py).

For each beta: fit at r = 1, 2, ... (each warm-started from the previous r), record the error, the
gradient at the truth (zero iff the truth is a stationary point, i.e. no window bias) and the
spectral spread of H_W (double precision needs spread <~ 25-30). With --full also evaluate the
full-chain window (r = n - 1, full data) at the truth.

    OMP_NUM_THREADS=8 python scripts/run_osm_window.py --n 12 --beta 0.5,1,1.5 --r 1,2,3,4,5 --full \
        --out results/n12_g1_osm_window.json
Run under a memory cap (the full 12-site window needs ~3 GB):
    systemd-run --user --scope -q -p MemoryMax=6G -p MemorySwapMax=0 python scripts/run_osm_window.py ...
"""
import argparse
import json
import time

import numpy as np

from gibbs_learn import ExactExpectations, gibbs_state, hamiltonian_qobj, states
from gibbs_learn.osm_window import WindowOSM
from gibbs_learn.paulis import encode, geometrically_local, symmetric_strings


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", choices=["tfim", "dis"], default="tfim")
    ap.add_argument("--n", type=int, default=12)
    ap.add_argument("--beta", type=lambda s: [float(x) for x in s.split(",")], default=[1.0])
    ap.add_argument("--r", type=lambda s: [int(x) for x in s.split(",")], default=[1, 2, 3])
    ap.add_argument("--full", action="store_true", help="also evaluate the full-chain window at the truth")
    ap.add_argument("--all-strings", action="store_true", help="vary all strings, not only symmetric ones")
    ap.add_argument("--maxiter", type=int, default=3000)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    if args.model == "tfim":
        terms, kv = states.tfim_terms(args.n, 1.0), 2
    else:
        terms, kv = states.disordered_nnn_terms(args.n)[0], 3
    V = geometrically_local(args.n, kv)
    if not args.all_strings:
        V = V[symmetric_strings(V)]
    coeff = dict(zip(encode(np.array([d for d, _ in terms])).tolist(), [c for _, c in terms]))
    u = np.array([coeff.get(k, 0.0) for k in encode(V).tolist()])

    results = []
    for beta in args.beta:
        rho = gibbs_state(hamiltonian_qobj(terms), beta, as_qobj=False)
        src = ExactExpectations(rho)
        truth = beta * u
        th = None
        for r in sorted(args.r):
            t0 = time.time()
            P = WindowOSM(src, V, r, rho=rho)
            _, g_truth = P.loss_grad(truth)
            th, info = P.solve(th, maxiter=args.maxiter)
            o = dict(model=args.model, n=args.n, beta=beta, r=r, Wmax=P.Wmax, nV=len(V),
                     linf=float(np.abs(th - truth).max()), beta_hat=float(th @ u / (u @ u)),
                     grad_at_truth=float(np.abs(g_truth).max()), spread_max=P.spread_max,
                     min_rdm_eig=P.min_rdm_eig, **info, time=time.time() - t0)
            o["theta"] = th.tolist()
            results.append(o)
            print(f"beta={beta:g} r={r} W={P.Wmax} | Linf={o['linf']:.3e} beta_hat={o['beta_hat']:.5f} "
                  f"|grad(truth)|={o['grad_at_truth']:.1e} spread={o['spread_max']:.1f} "
                  f"loss={o['loss']:.10e} grad={o['grad']:.1e} it={o['iters']} "
                  f"{'ok' if o['success'] else o['message']} t={o['time']:.0f}s", flush=True)
            if args.out:
                with open(args.out, "w") as f:
                    json.dump(results, f, indent=1)
        if args.full:
            t0 = time.time()
            P = WindowOSM(src, V, args.n - 1, rho=rho)
            L, g = P.loss_grad(truth)
            o = dict(model=args.model, n=args.n, beta=beta, r=args.n - 1, Wmax=P.Wmax, full_at_truth=True,
                     loss_at_truth=L, grad_at_truth=float(np.abs(g).max()), spread_max=P.spread_max,
                     time=time.time() - t0)
            results.append(o)
            print(f"beta={beta:g} FULL CHAIN at truth: |grad|={o['grad_at_truth']:.1e} "
                  f"spread={o['spread_max']:.1f} t={o['time']:.0f}s", flush=True)
            if args.out:
                with open(args.out, "w") as f:
                    json.dump(results, f, indent=1)


if __name__ == "__main__":
    main()
