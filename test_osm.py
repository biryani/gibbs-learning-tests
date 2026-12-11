"""Checks for osm.py (n=6): analytic gradient vs finite differences, and the integration-by-parts
identity  L(theta) + <|D H'|^2> == <|D^(d) H_theta - D H'|^2>  with the exact score D H' = F - e^{-H'} F e^{H'}."""
import numpy as np, scipy.linalg as sla, time, math
from eeb import tfim_terms, dense_from_terms, gibbs, geometrically_local, kron_op
from osm import OSM
n, beta = 6, 1.0
terms = tfim_terms(n, 1.0); Hd = dense_from_terms(n, terms); rho = gibbs(Hd, beta)
V = geometrically_local(n, 2); codes = {tuple(d): c for d, c in terms}
u = beta*np.array([codes.get(tuple(d), 0.0) for d in V])
rng = np.random.default_rng(0)
th = u + 0.1*rng.standard_normal(len(V))
for d in (1, 2, 3):
    P = OSM(rho, n, V, d)
    L, g = P.fg(th)
    e = rng.standard_normal(len(V)); h = 1e-6
    fd = (P.fg(th+h*e)[0]-P.fg(th-h*e)[0])/(2*h)
    # IBP identity on the full space
    Hth = dense_from_terms(n, [(V[i], th[i]) for i in range(len(V))])
    full = 0.0; const = 0.0
    for m in range(n):
        for a in (1, 3):
            F = kron_op(n, {m: a})
            Dth = np.zeros_like(F); Bc = F.copy()
            for l in range(1, d+1):
                Bc = Hth@Bc - Bc@Hth; Dth += (-1)**(l+1)/math.factorial(l)*Bc
            E = sla.expm(beta*Hd)  # H' = beta*Hd
            Dp = F - sla.expm(-beta*Hd)@F@E
            full += np.real(np.trace(rho@(Dth-Dp).conj().T@(Dth-Dp)))
            const += np.real(np.trace(rho@Dp.conj().T@Dp))
    print(f"d={d} W={P.Wmax} grad check {g@e:.10e} vs {fd:.10e};  IBP: L+const={L+const:.12e} direct={full:.12e}")
