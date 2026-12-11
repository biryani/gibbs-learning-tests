"""SDP vs OSM on the same shot-noisy datasets: L-inf error vs total shots.

For every (beta, N, seed) one dataset is defined (seeded, order-independent sampling); the SDP at
each k and OSM at each d read it through their own SampledExpectations object, so each run's
budget counts only the strings that method measured: total shots = N * distinct strings.

Results are appended one JSON object per line to --out; finished runs are skipped on restart.
Cheap runs go first (small k/d, all N), so partial results are usable.

    systemd-run --user --scope -q -p MemoryMax=6G -p MemorySwapMax=0 \
        python scripts/compare.py --out results/compare/tfim_n12.jsonl
"""
import argparse
import json
import os
import time

import numpy as np

from gibbs_learn import ExactExpectations, SampledExpectations, gibbs_state, hamiltonian_qobj, states
from gibbs_learn.osm import OSM
from gibbs_learn.osm_cheb import ChebOSM, interval_from
from gibbs_learn.paulis import encode, geometrically_local
from gibbs_learn.sdp import learn


def lst(t):
    """Comma list; an empty string (or 'none') gives an empty list, to switch a method off."""
    return lambda s: [] if s.strip().lower() in ("", "none") else [t(float(x)) if t is int else t(x)
                                                                   for x in s.split(",")]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--n", type=int, default=12)
    ap.add_argument("--beta", type=lst(float), default=[0.5, 1, 2, 4])
    ap.add_argument("--shots", default="1e2,1e3,1e4,1e5,1e6,1e7,1e8,inf")
    ap.add_argument("--seeds", type=lst(int), default=[0, 1, 2])
    ap.add_argument("--sdp-k", type=lst(int), default=[1, 2, 3])
    ap.add_argument("--osm-d", type=lst(int), default=[1, 2, 3])
    ap.add_argument("--cheb-d", type=lst(int), default=[],
                    help="Chebyshev-OSM depths (off by default); interval = energy spread of the d=1 windows under the d=1 Taylor-OSM fit")
    ap.add_argument("--gtol", type=float, default=1e-13)
    ap.add_argument("--dfloor", type=float, default=1e-9)
    ap.add_argument("--procs", type=int, default=4, help="OSM worker processes")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    shots_all = [None if s.strip() == "inf" else int(float(s)) for s in args.shots.split(",")]

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    done = set()
    if os.path.exists(args.out):
        for line in open(args.out):
            r = json.loads(line)
            done.add((r["method"], r["size"], r["beta"], r["shots"], r["seed"]))

    n = args.n
    terms = states.tfim_terms(n, 1.0)
    V = geometrically_local(n, 2)
    coeff = dict(zip(encode(np.array([d for d, _ in terms])).tolist(), [c for _, c in terms]))
    u = np.array([coeff.get(key, 0.0) for key in encode(V).tolist()])

    # cheap first: order jobs by (size, method) then beta, shots, seed
    sizes = {"osm": args.osm_d, "sdp": args.sdp_k, "cheb": args.cheb_d}
    jobs = [(m, s) for s in sorted(set().union(*sizes.values()))
            for m in ("osm", "cheb", "sdp") if s in sizes[m]]
    exact = {}
    for method, size in jobs:
        for beta in args.beta:
            for shots in shots_all:
                for seed in ([0] if shots is None else args.seeds):
                    key = (method, size, beta, shots, seed)
                    if key in done:
                        continue
                    if beta not in exact:
                        exact[beta] = ExactExpectations(gibbs_state(hamiltonian_qobj(terms), beta, as_qobj=False))
                    src = SampledExpectations(exact[beta], shots, seed=seed)
                    truth = beta * u
                    t0 = time.time()
                    rec = dict(method=method, size=size, k=size if method == "sdp" else size + 1,
                               beta=beta, shots=shots, seed=seed, n=n)
                    try:
                        if method == "sdp":
                            o = learn(src, size, kv=2, q=1, gtol=args.gtol, dfloor=args.dfloor,
                                      check_bisection=False)
                            h = o["h"]
                            rec.update(status=o["status"], unbounded=o["at_bound"], mu=o["mu"],
                                       n_floored=o["n_floored"], n_dropped=o["n_dropped"])
                        else:
                            prev = [json.loads(l) for l in open(args.out)] if os.path.exists(args.out) else []
                            same = lambda r, m, s: (r["method"] == m and r["size"] == s and r["beta"] == beta and
                                                    r["shots"] == shots and r["seed"] == seed and "theta" in r)
                            warm = [r for r in prev if same(r, method, size - 1)]
                            if method == "osm":
                                P = OSM(src, V, size)
                            else:
                                t1 = [r for r in prev if same(r, "osm", 1)]
                                th1 = (np.array(t1[0]["theta"]) if t1 else
                                       OSM(SampledExpectations(exact[beta], shots, seed=seed), V, 1).solve()[0])
                                P = ChebOSM(src, V, size, a=interval_from(th1, V, 1, n))  # local (d=1) interval: see osm_cheb
                                rec["cheb_a"] = P.a
                                if not warm:
                                    warm = [dict(theta=th1.tolist())]
                            h, info = P.solve(np.array(warm[0]["theta"]) if warm else None, procs=args.procs)
                            rec.update(status="ok" if info["success"] else info["message"], grad=info["grad"],
                                       min_rdm_eig=P.min_rdm_eig, theta=h.tolist())
                        ok = h is not None and not rec.get("unbounded", False)
                        rec["linf"] = float(np.abs(h - truth).max()) if ok else None
                    except Exception as e:  # record and move on; one bad cell must not stop the sweep
                        rec.update(status=f"error: {type(e).__name__}: {e}", linf=None)
                    rec["strings"] = src.distinct_strings_used()
                    rec["total_shots"] = None if shots is None else rec["strings"] * shots
                    rec["time"] = time.time() - t0
                    with open(args.out, "a") as f:
                        f.write(json.dumps(rec) + "\n")
                    lin = rec["linf"]
                    print(f"{method} {'k' if method == 'sdp' else 'd'}={size} beta={beta:g} N={shots or 'inf'} "
                          f"seed={seed} | Linf={'nan' if lin is None else f'{lin:.2e}'} strings={rec['strings']} "
                          f"{rec['status']} t={rec['time']:.0f}s", flush=True)


if __name__ == "__main__":
    main()
