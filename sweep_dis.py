"""Noise-free EEB learning (paper's dense formulation) for a disordered TFIM with NNN couplings:
   H = -sum_i J_i Z_i Z_{i+1} - sum_i K_i Z_i Z_{i+2} - sum_i g_i X_i
Variational set: all geometrically 3-local Paulis.  Data: exact Gibbs state (ED)."""
import numpy as np, sys, time, json, os
import scipy.linalg as sla
import eeb
from eeb import *

def lmin(M):
    w, U = sla.eigh(M, subset_by_index=[0, 0], driver="evr")
    return w[0], U[:, 0]
eeb.lam_min = lmin
GTOL = float(os.environ.get('GTOL', '1e-13')); DFLOOR = float(os.environ.get('DFLOOR', '0'))
KV = 3

def disordered_terms(n, seed=7, gbar=0.5):
    rng = np.random.default_rng(seed)
    J = rng.uniform(0.7, 1.3, n - 1)          # NN ferro couplings
    K = rng.uniform(0.1, 0.4, n - 2)          # NNN ferro couplings
    g = rng.uniform(gbar - 0.2, gbar + 0.2, n)  # transverse fields, mean 1/2 -> Z-ordered phase
    terms = []
    for i in range(n - 1):
        d = np.zeros(n, np.int64); d[i] = d[i + 1] = 3; terms.append((d, -J[i]))
    for i in range(n - 2):
        d = np.zeros(n, np.int64); d[i] = d[i + 2] = 3; terms.append((d, -K[i]))
    for i in range(n):
        d = np.zeros(n, np.int64); d[i] = 1; terms.append((d, -g[i]))
    return terms, dict(J=J.tolist(), K=K.tolist(), g=g.tolist())

def analyze(T, n, k, u, beta):
    t0 = time.time()
    pb = EEBProblem(T, n, k, verbose=False, kv=KV)
    null, gw = pb.stationarity_nullspace(nrows=int(os.environ.get("NROWS", "120")), tol=1e-14)
    gws = np.sort(gw) / gw.max()
    out = dict(n=n, k=k, beta=beta, r=pb.r, nV=len(pb.V), n_comm_terms=len(pb.e_alpha),
               psd_block=pb.r, psd_cone_dim=pb.r * (pb.r + 1) // 2, eq_constraints_real=pb.r * pb.r,
               null_dim=len(null), gram_gap=float(gws[len(null)]))
    if len(null) != 1:
        out["error"] = f"null dim {len(null)}"; out["time"] = time.time() - t0; return out
    v = null[0] * np.sign(null[0] @ u)
    pb.whiten(gtol=GTOL, dfloor=DFLOOR)
    (B,), (res,) = pb.reduce(pb.H_of(v))
    L = pb.logDelta
    w0, U0 = np.linalg.eigh(L @ L + B @ B)
    sc = max(np.abs(np.linalg.eigvalsh(L)).max(), np.abs(np.linalg.eigvalsh(B)).max()) ** 2
    nz = int((w0 < 1e-11 * sc).sum())
    L, B = U0[:, nz:].conj().T @ L @ U0[:, nz:], U0[:, nz:].conj().T @ B @ U0[:, nz:]
    out.update(dropped=pb.n_dropped, zero_modes=nz, reduced_block=int(L.shape[0]),
               delta_min=float(pb.delta_min), antiherm=float(res))
    htrue = beta * u
    linf = lambda s: float(np.abs(s * v - htrue).max())
    try:
        s_star, f_star = maximize_lmin(L, [B], box=5000.0, tol=1e-11); s_star = s_star[0]
    except AssertionError:
        s_star, f_star = np.nan, np.nan
    out.update(f_star=float(f_star), s_star=float(s_star))
    out["linf_star"] = linf(s_star) if not np.isnan(s_star) else None
    out["linf_worst"] = None; out["truth_inside"] = False
    if not np.isnan(s_star) and f_star >= 0:
        iv = feasible_interval(L, B, s_star, eps=1e-11, tol=1e-10)
        if iv:
            out["linf_worst"] = max(linf(iv[0]), linf(iv[1]))
            sb = beta * (u @ u) / (v @ u)           # s at which s*v best matches beta*u
            out["truth_inside"] = bool(iv[0] - 1e-9 <= sb <= iv[1] + 1e-9)
            out["linf_dir_floor"] = linf(sb)        # error from direction alone
    out["time"] = time.time() - t0
    return out

if __name__ == "__main__":
    n = int(sys.argv[1]); kmax = int(sys.argv[2]); betas = [float(b) for b in sys.argv[3].split(",")]
    outf = sys.argv[4]
    terms, params = disordered_terms(n)
    codes = {tuple(d): c for d, c in terms}
    u = np.array([codes.get(tuple(d), 0.0) for d in geometrically_local(n, KV)])
    Hd = dense_from_terms(n, terms); ev = np.linalg.eigvalsh(Hd)
    print(f"n={n} params {json.dumps({k: np.round(v, 3).tolist() for k, v in params.items()})}")
    print(f"spectrum: E1-E0={ev[1]-ev[0]:.2e}  E2-E0={ev[2]-ev[0]:.3f}  bandwidth={ev[-1]-ev[0]:.2f}", flush=True)
    results = dict(model=params, runs=[])
    for beta in betas:
        T = pauli_table(gibbs(Hd, beta), n)
        for k in range(1, kmax + 1):
            o = analyze(T, n, k, u, beta); results["runs"].append(o)
            if "error" in o:
                print(f"beta={beta} k={k} r={o['r']} nV={o['nV']}  {o['error']}", flush=True)
            else:
                ls, lw = o["linf_star"], o["linf_worst"]
                print(f"beta={beta:4.1f} k={k} | SDP: {o['r']}x{o['r']} PSD block, {o['nV']} vars, "
                      f"{o['eq_constraints_real']} eq | reduced block {o['reduced_block']} (zm={o['zero_modes']}, dropped={o['dropped']}) "
                      f"| Linf(sol)={'nan' if ls is None else f'{ls:.2e}'} Linf(worst)={'n/a' if lw is None else f'{lw:.2e}'} "
                      f"in={int(o['truth_inside'])} gramgap={o['gram_gap']:.0e} maxλ={o['f_star']:.1e} δmin={o['delta_min']:.1e} t={o['time']:.0f}s", flush=True)
            json.dump(results, open(outf, "w"), indent=1)
