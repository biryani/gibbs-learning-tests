"""The matrix-EEB SDP, solved through CVXPY.

Solver: SDPA by default (interior point, memory ~ block size squared). CVXOPT is a tested
fallback; ``solver="MOSEK"`` or any other CVXPY solver name also works. Avoid CLARABEL for large
blocks (its KKT system is dense in the svec dimension: memory ~ r**4) and expect SCS to be slow and
inaccurate here (first-order; the PSD margin to resolve is tiny compared with ``log Delta``).

Pipeline (``learn``):

1. **Equality constraints.** ``H(h) = H(h)^dag`` is linear in ``h``. With exact data its null
   space is (generically) the line through the true Hamiltonian; with shot noise there is no
   exact null space. We keep the ``q`` lowest eigenvectors of the stationarity Gram matrix as a
   basis ``h = V_q c`` (``q = 1`` reproduces the old two-stage code; a larger ``q`` lets the PSD
   constraint choose the direction too).
2. **PSD constraint.** ``min mu  s.t.  log Delta + sum_t c_t B_t + mu I >= 0,  |c|_inf <= cmax``,
   in whitened coordinates, with complex Hermitian blocks embedded as real symmetric ones.
3. **Exact zero modes.** Operators in span(P) that commute with rho (h itself, conserved charges)
   satisfy ``L z = B(c_true) z = 0`` and pin ``lambda_min`` at 0 for every scale, which makes the
   optimum flat and degenerate (first-order solvers then stall). Common null vectors of ``L`` and
   ``B_1`` (the lowest Gram eigenvector, the best guess of the true direction) are projected out
   before solving. With noisy data they are not exact and none are found.

Only ``solve_lmi`` touches the solver.
"""
from __future__ import annotations

import time

import numpy as np

from .eeb import EEBData

SOLVER_DEFAULTS = {
    "SDPA": {},
    "CVXOPT": {},
    "MOSEK": {},
    "SCS": dict(eps_abs=1e-9, eps_rel=1e-9, max_iters=200_000),
}


def real_embed(M: np.ndarray) -> np.ndarray:
    """Hermitian ``M`` -> real symmetric ``[[Re, -Im], [Im, Re]]`` (PSD iff ``M`` is PSD).
    Real ``M`` is returned unchanged."""
    if not np.iscomplexobj(M) or np.abs(M.imag).max() == 0:
        return np.ascontiguousarray(M.real)
    return np.block([[M.real, -M.imag], [M.imag, M.real]])


def solve_lmi(L, Bs, solver: str = "SDPA", cmax: float = 1e3, **solver_opts) -> dict:
    """``min mu s.t. L + sum_t c_t B_t + mu I >= 0, |c|_inf <= cmax`` over real ``c``, ``mu``.

    This is the only function that talks to a solver. ``solver`` is any CVXPY solver name
    (``"SDPA"``, ``"CVXOPT"``, ``"MOSEK"``, ...); ``solver_opts`` are passed to ``Problem.solve`` on top of
    ``SOLVER_DEFAULTS[solver]``."""
    import cvxpy as cp

    cplx = any(np.iscomplexobj(M) and np.abs(M.imag).max() > 0 for M in [L, *Bs])
    emb = real_embed if cplx else (lambda M: np.ascontiguousarray(M.real))
    Lr, Brs = emb(L), [emb(B) for B in Bs]
    c, mu = cp.Variable(len(Bs)), cp.Variable()
    expr = Lr + mu * np.eye(len(Lr))
    for t, Br in enumerate(Brs):
        expr = expr + c[t] * Br
    prob = cp.Problem(cp.Minimize(mu), [expr >> 0, cp.abs(c) <= cmax])
    opts = {**SOLVER_DEFAULTS.get(solver.upper(), {}), **solver_opts}
    t0 = time.time()
    prob.solve(solver=solver.upper(), **opts)
    st = prob.solver_stats
    cv = None if c.value is None else np.asarray(c.value, float)
    return dict(c=cv, mu=None if mu.value is None else float(mu.value), status=prob.status,
                solver=solver.upper(), iters=getattr(st, "num_iters", None),
                solve_time=time.time() - t0,
                at_bound=bool(cv is not None and np.abs(cv).max() > 0.999 * cmax))


def lambda_min(M) -> float:
    return float(np.linalg.eigvalsh(M)[0])


def zero_mode_complement(L, B, tol: float = 1e-11) -> tuple[np.ndarray, int]:
    """Orthonormal basis of the complement of the common null space of ``L`` and ``B``."""
    w, U = np.linalg.eigh(L @ L + B @ B)
    sc = max(np.abs(np.linalg.eigvalsh(L)).max(), np.abs(np.linalg.eigvalsh(B)).max()) ** 2
    nz = int((w < tol * sc).sum())
    return U[:, nz:], nz


# ---------------- 1-D reference (no solver): bisection, as in the old code ----------------
def bisect_1d(L, B, box: float = 1e3, tol: float = 1e-11) -> float | None:
    """``argmax_s lambda_min(L + s B)`` by bisection on the supergradient (None if outside box)."""
    def slope(s):
        w, U = np.linalg.eigh(L + s * B)
        u = U[:, 0]
        return np.vdot(u, B @ u).real

    lo, hi = -box, box
    if not slope(lo) > 0 > slope(hi):
        return None
    while hi - lo > tol * max(1, abs(hi)):
        mid = 0.5 * (lo + hi)
        lo, hi = (mid, hi) if slope(mid) > 0 else (lo, mid)
    return 0.5 * (lo + hi)


def feasible_interval_1d(L, B, s_in, eps: float = 1e-11, smax: float = 1e4, tol: float = 1e-10):
    """``{s : lambda_min(L + s B) >= -eps}`` around a feasible ``s_in`` (None if unbounded or
    ``s_in`` infeasible)."""
    scale = max(1.0, np.abs(np.linalg.eigvalsh(L)).max())
    feas = lambda s: lambda_min(L + s * B) >= -eps * scale * max(1, abs(s))
    if not feas(s_in):
        return None
    out = []
    for direction in (-1, 1):
        a, step = s_in, max(1e-3, 0.05 * abs(s_in))
        b = s_in + direction * step
        while feas(b):
            a, step = b, 2 * step
            b = s_in + direction * step
            if abs(b) > smax:
                return None
        while abs(b - a) > tol * max(1, abs(a)):
            mid = 0.5 * (a + b)
            a, b = (mid, b) if feas(mid) else (a, mid)
        out.append(a)
    return tuple(out)


# ---------------- full pipeline ----------------
def noise_levels(data: EEBData, shots: int | None, gtol: float, dfloor: float) -> tuple[float, float, float]:
    """Effective ``(gtol, dfloor, eps_G)``. For finite shots, ``eps_G = 2 sqrt(r / shots)`` bounds
    the spectral norm of the noise in ``G``; eigenvalues of ``G`` below ``10 eps_G`` are dropped and
    ``Delta`` is floored at the whitened noise level ``2 eps_G / g_min_kept``. User values act as
    lower bounds."""
    if shots is None:
        return gtol, dfloor, 0.0
    eps_G = 2 * np.sqrt(data.r / shots)
    g = np.linalg.eigvalsh(data.G)
    gtol = max(gtol, 10 * eps_G / g.max())
    g_kept = g[g > gtol * g.max()]
    return gtol, max(dfloor, 2 * eps_G / g_kept.min()), float(eps_G)


def learn(source, k: int, kv: int = 2, q: int = 1, solver: str = "SDPA", gtol: float = 1e-10,
          dfloor: float = 1e-12, cmax: float = 1e3, nrows: int | None = 120,
          check_bisection: bool = True, verbose: bool = False, noise_aware: bool = False,
          **solver_opts) -> dict:
    """Learn ``beta * H`` (coefficients on ``geometrically_local(n, kv)``) from ``source``.

    By default noisy data are used as if exact (plug-in): only ``gtol``/``dfloor`` are applied.
    ``noise_aware=True`` raises both to the shot-noise level (see ``noise_levels``); that is very
    conservative and often leaves the scale unbounded."""
    t0 = time.time()
    data = EEBData(source, k, kv=kv, verbose=verbose)
    w, U = data.stationarity_gram(nrows=nrows)
    Vq = U[:, :q]                                          # nV x q basis for h
    shots = getattr(source, "shots", None)
    gtol_eff, dfloor_eff, eps_G = noise_levels(data, shots if noise_aware else None, gtol, dfloor)
    wt = data.whiten(gtol_eff, dfloor_eff)
    Bs, antiherm = wt.blocks(Vq.T)
    L = wt.L
    t_build = time.time() - t0

    # Exact zero modes: common null vectors of L and the best-guess direction B_1 (h itself and
    # conserved charges for exact data). They make the optimum flat at mu = 0, so remove them first.
    Uc, zero_modes = zero_mode_complement(L, Bs[0])
    Lp, Bps = L, Bs
    if zero_modes:
        Lp = Uc.conj().T @ L @ Uc
        Bps = [Uc.conj().T @ B @ Uc for B in Bs]
    sol = solve_lmi(Lp, Bps, solver=solver, cmax=cmax, **solver_opts)

    out = dict(n=data.n, k=k, kv=kv, q=q, r=data.r, nV=len(data.V), shots=shots,
               settings=getattr(source, "distinct_strings_used", lambda: None)(),
               gram_eigs=(w[:min(len(w), q + 3)] / w.max()).tolist(), gtol=gtol_eff,
               dfloor=dfloor_eff, eps_G=eps_G, antiherm=antiherm, zero_modes=zero_modes,
               block=int(Lp.shape[0]), t_build=t_build, **wt.info, **sol)
    out["h"] = None if sol["c"] is None else (Vq @ sol["c"])
    if check_bisection and q == 1 and sol["c"] is not None:
        s_b = bisect_1d(Lp, Bps[0], box=cmax)
        out["c_bisect"] = s_b
        if s_b is not None and lambda_min(Lp + s_b * Bps[0]) >= 0:
            out["c_interval"] = feasible_interval_1d(Lp, Bps[0], s_b)
        out["v"] = Vq[:, 0]
    out["time"] = time.time() - t0
    return out
