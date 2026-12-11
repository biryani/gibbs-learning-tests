"""Learn beta*H with operator score matching (L-BFGS) from exact or shot-noisy Gibbs-state data.

Depths are run in increasing order, each warm-started from the previous depth's solution.
Matched operator size: k = d + 1 (clean TFIM, 2-local terms), k = 2d + 1 (NNN chain, 3-local).

Examples
--------
    python scripts/run_osm.py --model tfim --n 12 --beta 0.5,1 --d 1,2,3 --out results/osm_exact.json
    python scripts/run_osm.py --model tfim --n 12 --beta 1 --d 1,2 --shots 1e4,1e6 --seeds 0,1,2
MPO engine (deep windows; see gibbs_learn/osm_mpo.py), warm-started from stored d=4 solutions:
    OMP_NUM_THREADS=1 python scripts/run_osm.py --engine mpo --n 12 --beta 1 --d 5,6,7,8 --procs 4 \
        --init results/n12_g1_osm_d4.json --out results/n12_g1_osm_mpo.json
With --engine mpo the final gradient is checked by central differences along random directions
(``fd_relerr``): the MPO gradient is unreliable very close to low-rank points such as the truth.
Run under a memory cap (an OOM kill otherwise takes down the whole terminal session):
    systemd-run --user --scope -q -p MemoryMax=6G -p MemorySwapMax=0 python scripts/run_osm.py ...
"""
import argparse
import json
import time

import numpy as np

from gibbs_learn import ExactExpectations, SampledExpectations, gibbs_state, hamiltonian_qobj, states
from gibbs_learn.osm import OSM
from gibbs_learn.paulis import encode, geometrically_local, symmetric_strings


def floats(s):
    return [float(x) for x in s.split(",")]


def ints(s):
    return [int(x) for x in s.split(",")]


def shots_list(s):
    return [None if x.strip().lower() in ("inf", "none", "exact") else int(float(x)) for x in s.split(",")]


def fd_check(P, th, ndirs, h=1e-4, seed=0):
    """(largest |g.u - central difference| over random unit u, |g|). At a converged point |g| is
    tiny, so compare the error with the gradient tolerance, not with |g|; the difference quotient
    has O(h**2) curvature error and O(loss noise / h) roundoff."""
    _, g = P.loss_grad(th)
    rng = np.random.default_rng(seed)
    worst = 0.0
    for _ in range(ndirs):
        u = rng.normal(size=len(th))
        u /= np.linalg.norm(u)
        fd = (P.loss_grad(th + h * u)[0] - P.loss_grad(th - h * u)[0]) / (2 * h)
        worst = max(worst, abs(fd - g @ u))
    return float(worst), float(np.linalg.norm(g))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", choices=["tfim", "dis"], default="tfim")
    ap.add_argument("--n", type=int, default=8)
    ap.add_argument("--g", type=float, default=1.0, help="TFIM transverse field")
    ap.add_argument("--model-seed", type=int, default=7, help="disorder realisation")
    ap.add_argument("--beta", type=floats, default=[1.0])
    ap.add_argument("--d", type=ints, default=[1, 2], help="Taylor depths (run in increasing order)")
    ap.add_argument("--shots", type=shots_list, default=[None], help="comma list; 'inf' = exact data")
    ap.add_argument("--seeds", type=ints, default=[0], help="dataset seeds (ignored for exact data)")
    ap.add_argument("--procs", type=int, default=1, help="worker processes for the directions")
    ap.add_argument("--maxiter", type=int, default=3000)
    ap.add_argument("--out", default=None)
    ap.add_argument("--engine", choices=["dense", "mpo"], default="dense")
    ap.add_argument("--rtol", type=float, default=1e-10, help="MPO truncation (engine mpo)")
    ap.add_argument("--init", default=None,
                    help="json of earlier results: warm-start the first depth from the theta stored for "
                         "(beta, d - 1) (exact data only)")
    ap.add_argument("--symmetric", action="store_true",
                    help="vary only strings allowed by the model's symmetries (real, prod-X even); same "
                         "minimiser, and the MPO gradient is exact there (the full set's minimiser has "
                         "exactly-zero coefficients, i.e. sits on a low-rank point)")
    ap.add_argument("--fd-dirs", type=int, default=4, help="finite-difference gradient checks (engine mpo)")
    args = ap.parse_args()

    if args.model == "tfim":
        terms, kv = states.tfim_terms(args.n, args.g), 2
    else:
        terms, kv = states.disordered_nnn_terms(args.n, seed=args.model_seed)[0], 3
    V = geometrically_local(args.n, kv)
    if args.symmetric:
        V = V[symmetric_strings(V)]
    keys = encode(V).tolist()
    coeff = dict(zip(encode(np.array([d for d, _ in terms])).tolist(), [c for _, c in terms]))
    u = np.array([coeff.get(key, 0.0) for key in keys])

    results = []
    for beta in args.beta:
        t0 = time.time()
        rho = gibbs_state(hamiltonian_qobj(terms), beta, as_qobj=False)
        exact = ExactExpectations(rho)
        print(f"# {args.model} n={args.n} beta={beta}: Gibbs state + data source in {time.time() - t0:.0f}s",
              flush=True)
        for shots in args.shots:
            for seed in ([0] if shots is None else args.seeds):
                src = SampledExpectations(exact, shots, seed=seed)
                th = None
                if args.init and shots is None:
                    d0 = min(args.d) - 1
                    prev = [r for r in json.load(open(args.init)) if r["beta"] == beta and r["d"] == d0]
                    if prev:
                        old = prev[0]["theta"]
                        if len(old) == len(V):
                            th = np.array(old)
                        else:  # stored for another string set: map by string
                            okeys = encode(geometrically_local(args.n, kv)).tolist()
                            assert len(okeys) == len(old), "unknown string set in --init"
                            omap = dict(zip(okeys, old))
                            th = np.array([omap[k] for k in keys])
                        print(f"# warm start from {args.init} (beta={beta:g}, d={d0})", flush=True)
                for d in sorted(args.d):
                    t0 = time.time()
                    if args.engine == "mpo":
                        from gibbs_learn.osm_mpo import MPOOSM, dense_window_mpos
                        # exact data: window MPOs by partial trace of the dense state (no 4**W tables)
                        cb = dense_window_mpos(rho, args.n) if shots is None else None
                        P = MPOOSM(src, V, d, rtol=args.rtol, rho_mpo=cb)
                    else:
                        P = OSM(src, V, d)
                    th, info = P.solve(th, maxiter=args.maxiter, procs=args.procs)
                    extra = {}
                    if args.engine == "mpo":
                        extra["fd_abserr"], extra["fd_gnorm"] = fd_check(P, th, args.fd_dirs)
                        extra["max_bond"] = max(D.max_bond for D in P.dirs)  # set by fd_check (parent)
                    o = dict(model=args.model, n=args.n, beta=beta, shots=shots, seed=seed, d=d,
                             k_match=1 + d * (kv - 1), nV=len(V), Wmax=P.Wmax,
                             min_rdm_eig=P.min_rdm_eig, settings=src.distinct_strings_used(),
                             linf=float(np.abs(th - beta * u).max()),
                             beta_hat=float(th @ u / (u @ u)), **info, **extra, time=time.time() - t0)
                    o["theta"] = th.tolist()
                    results.append(o)
                    print(f"beta={beta:g} shots={shots if shots else 'inf'} seed={seed} d={d} k={o['k_match']} "
                          f"W={P.Wmax} | Linf={o['linf']:.3e} beta_hat={o['beta_hat']:.5f} loss={o['loss']:.10e} "
                          f"grad={o['grad']:.1e} it={o['iters']} {'ok' if o['success'] else o['message']} "
                          f"| min eig(rho_W)={o['min_rdm_eig']:.1e} settings={o['settings']}"
                          + (f" bond={o['max_bond']} fd_err={o['fd_abserr']:.1e} (|g|={o['fd_gnorm']:.1e})"
                             if "max_bond" in o else "")
                          + f" t={o['time']:.0f}s",
                          flush=True)
                    if args.out:
                        with open(args.out, "w") as f:
                            json.dump(results, f, indent=1)


if __name__ == "__main__":
    main()
