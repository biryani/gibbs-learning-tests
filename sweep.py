"""Noise-free EEB learning of beta*H_TFIM on an open n-site chain, vs beta and k."""
import numpy as np, sys, time, json
import scipy.linalg as sla
import eeb, os
GTOL = float(os.environ.get('GTOL', '1e-8'))
USE_FF = os.environ.get('FF', '0') == '1'
DFLOOR = float(os.environ.get('DFLOOR', '1e-9'))
from eeb import *

def lmin(M):
    w, U = sla.eigh(M, subset_by_index=[0, 0], driver="evr")
    return w[0], U[:, 0]
eeb.lam_min = lmin

def analyze(T, n, k, u, beta):
    t0 = time.time()
    pb = EEBProblem(T, n, k, verbose=False)
    null, gw = pb.stationarity_nullspace(nrows=int(os.environ.get("NROWS", "120")))
    assert len(null) == 1, f"null dim {len(null)}"
    v = null[0] * np.sign(null[0] @ u)
    dir_err = np.abs(v - u / np.linalg.norm(u)).max()
    pb.whiten(gtol=GTOL, dfloor=DFLOOR)
    (B,), (res,) = pb.reduce(pb.H_of(v))
    L = pb.logDelta
    # s-independent exact zero modes (operators in span(P) commuting with rho, e.g. h itself and other
    # conserved charges): L z = B z = 0.  They pin lambda_min to 0 for every s, so project them out.
    w0, U0 = np.linalg.eigh(L @ L + B @ B)
    sc = max(np.abs(np.linalg.eigvalsh(L)).max(), np.abs(np.linalg.eigvalsh(B)).max()) ** 2
    nz = int((w0 < 1e-11 * sc).sum())
    gap0 = float(w0[nz] / sc)
    L, B = U0[:, nz:].conj().T @ L @ U0[:, nz:], U0[:, nz:].conj().T @ B @ U0[:, nz:]
    try:
        s_star, f_star = maximize_lmin(L, [B], box=2000.0, tol=1e-11); s_star = s_star[0]
    except AssertionError:
        s_star, f_star = np.nan, np.nan
    conv = (v @ u) / (u @ u)          # h = s v  <=>  "learned beta" b = s * conv  (u = J=1 Hamiltonian)
    out = dict(n=n, k=k, beta=beta, r=pb.r, dropped=pb.n_dropped, delta_min=float(pb.delta_min), n_small_delta=int(pb.n_small_delta),
               dir_err=float(dir_err), antiherm=float(res), zero_modes=nz, gap0=gap0, b_star=float(s_star * conv), f_star=float(f_star))
    if np.isnan(s_star):
        out["b_lo"], out["b_hi"] = None, None; out["unbounded"] = True
    elif f_star >= 0:
        iv = feasible_interval(L, B, s_star, eps=1e-11, tol=1e-10)
        out["b_lo"], out["b_hi"] = (iv[0] * conv, iv[1] * conv) if iv else (None, None)
    out["truth_inside"] = bool(out.get("b_lo") is not None and out["b_lo"] - 1e-9 <= beta <= out["b_hi"] + 1e-9)
    out["time"] = time.time() - t0
    return out

if __name__ == "__main__":
    n = int(sys.argv[1]); g = float(sys.argv[2]); kmax = int(sys.argv[3])
    betas = [float(b) for b in sys.argv[4].split(",")]
    outf = sys.argv[5]
    results = []
    for beta in betas:
        terms = tfim_terms(n, g)
        if not USE_FF:
            T = pauli_table(gibbs(dense_from_terms(n, terms), beta), n)
        codes = {tuple(d): c for d, c in terms}
        for k in range(1, kmax + 1):
            if USE_FF:
                from ffeval import FFEvaluator
                T = FFEvaluator(n, g, beta, k + 1)
            u = np.array([codes.get(tuple(d), 0.0) for d in geometrically_local(n, 2)])
            o = analyze(T, n, k, u, beta); o["g"] = g
            results.append(o)
            lo, hi = o.get("b_lo"), o.get("b_hi")
            print(f"g={g} beta={beta:6.3f} k={k} r={o['r']:5d}  b*={o['b_star']:.6f}  "+
                  (f"b_lo-β={lo-beta:+.2e} b_hi-β={hi-beta:+.2e}  " if lo is not None else "interval=None  ")+
                  f"zm={o['zero_modes']} gap0={o['gap0']:.0e} maxλ={o['f_star']:.2e} dropped={o['dropped']} δmin={o['delta_min']:.1e} nclip={o['n_small_delta']} "
                  f"in={int(o['truth_inside'])} dirErr={o['dir_err']:.1e} t={o['time']:.0f}s", flush=True)
            json.dump(results, open(outf, "w"), indent=1)
