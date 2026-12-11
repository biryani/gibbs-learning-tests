"""Learn beta*H with the matrix-EEB SDP from exact or shot-noisy Gibbs-state data.

Examples
--------
Noise-free check against the old results (clean TFIM, n = 12):
    python scripts/run_sdp.py --model tfim --n 12 --beta 1,2 --k 2,3 --out results/sdp_exact.json
Shot noise, 3 datasets per setting:
    python scripts/run_sdp.py --model tfim --n 12 --beta 1 --k 2 --shots 1e4,1e6,1e8 --seeds 0,1,2 \
        --out results/sdp_noise.json
Switch solver (any CVXPY solver installed):  --solver CVXOPT  or  --solver MOSEK
Run under a memory cap (an OOM kill otherwise takes down the whole terminal session):
    systemd-run --user --scope -q -p MemoryMax=6G -p MemorySwapMax=0 python scripts/run_sdp.py ...
"""
import argparse
import json
import time

import numpy as np

from gibbs_learn import ExactExpectations, SampledExpectations, gibbs_state, hamiltonian_qobj
from gibbs_learn import states
from gibbs_learn.paulis import encode, geometrically_local
from gibbs_learn.sdp import learn


def floats(s):
    return [float(x) for x in s.split(",")]


def ints(s):
    return [int(x) for x in s.split(",")]


def shots_list(s):
    return [None if x.strip().lower() in ("inf", "none", "exact") else int(float(x)) for x in s.split(",")]


def model(args):
    if args.model == "tfim":
        return states.tfim_terms(args.n, args.g), 2
    terms, _ = states.disordered_nnn_terms(args.n, seed=args.model_seed)
    return terms, 3


def jsonable(o):
    if isinstance(o, dict):
        return {k: jsonable(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [jsonable(v) for v in o]
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, np.generic):
        return o.item()
    return o


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", choices=["tfim", "dis"], default="tfim")
    ap.add_argument("--n", type=int, default=8)
    ap.add_argument("--g", type=float, default=1.0, help="TFIM transverse field")
    ap.add_argument("--model-seed", type=int, default=7, help="disorder realisation")
    ap.add_argument("--beta", type=floats, default=[1.0])
    ap.add_argument("--k", type=ints, default=[2])
    ap.add_argument("--shots", type=shots_list, default=[None], help="comma list; 'inf' = exact data")
    ap.add_argument("--seeds", type=ints, default=[0], help="dataset seeds (ignored for exact data)")
    ap.add_argument("--q", type=int, default=1, help="dimension of the h subspace kept from the equalities")
    ap.add_argument("--solver", default="SDPA", help="any CVXPY solver: SDPA, CVXOPT, MOSEK, SCS")
    ap.add_argument("--gtol", type=float, default=1e-10)
    ap.add_argument("--dfloor", type=float, default=1e-12)
    ap.add_argument("--cmax", type=float, default=1e3)
    ap.add_argument("--nrows", type=int, default=120, help="rows used for the stationarity Gram (0 = all)")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    terms, kv = model(args)
    V = geometrically_local(args.n, kv)
    coeff = dict(zip(encode(np.array([d for d, _ in terms])).tolist(), [c for _, c in terms]))
    u = np.array([coeff.get(key, 0.0) for key in encode(V).tolist()])

    results = []
    for beta in args.beta:
        t0 = time.time()
        rho = gibbs_state(hamiltonian_qobj(terms), beta, as_qobj=False)
        exact = ExactExpectations(rho)
        print(f"# {args.model} n={args.n} beta={beta}: Gibbs state + data source in {time.time() - t0:.0f}s",
              flush=True)
        for k in args.k:
            for shots in args.shots:
                for seed in ([0] if shots is None else args.seeds):
                    src = SampledExpectations(exact, shots, seed=seed)
                    o = learn(src, k, kv=kv, q=args.q, solver=args.solver, gtol=args.gtol,
                              dfloor=args.dfloor, cmax=args.cmax, nrows=args.nrows or None)
                    o.update(model=args.model, beta=beta, seed=seed, g=args.g if args.model == "tfim" else None)
                    h = o.pop("h")
                    v = o.pop("v", None)
                    if h is not None:
                        o["linf"] = float(np.abs(h - beta * u).max())
                        o["beta_hat"] = float(h @ u / (u @ u))
                        o["dir_err"] = float(1 - abs(h @ u) / (np.linalg.norm(h) * np.linalg.norm(u)))
                        o["h"] = h
                    if v is not None and o.get("c_bisect") is not None:
                        o["linf_bisect"] = float(np.abs(o["c_bisect"] * v - beta * u).max())
                        if o.get("c_interval"):
                            o["linf_worst"] = max(float(np.abs(c * v - beta * u).max()) for c in o["c_interval"])
                    results.append(o)
                    lin = o.get("linf")
                    if o.get("at_bound"):
                        print("  (scale hit the |c| <= cmax box: the SDP is unbounded at this k; errors below are meaningless)")
                    print(f"beta={beta:g} k={k} shots={shots if shots else 'inf'} seed={seed} q={args.q} "
                          f"r={o['r']} block={o['block']} | {o['solver']} {o['status']} it={o['iters']} "
                          f"{o['solve_time']:.1f}s | Linf={'nan' if lin is None else f'{lin:.2e}'} "
                          f"beta_hat={o.get('beta_hat', float('nan')):.6f} dirErr={o.get('dir_err', float('nan')):.1e} "
                          f"| bisect Linf={o.get('linf_bisect', float('nan')):.2e} worst={o.get('linf_worst', float('nan')):.2e} "
                          f"| mu={o['mu'] if o['mu'] is None else round(o['mu'], 8)} zm={o['zero_modes']} "
                          f"dmin={o['delta_min']:.1e} floored={o['n_floored']} dropped={o['n_dropped']} "
                          f"settings={o['settings']} t={o['time']:.0f}s", flush=True)
                    if args.out:
                        with open(args.out, "w") as f:
                            json.dump(jsonable(results), f, indent=1)


if __name__ == "__main__":
    main()
