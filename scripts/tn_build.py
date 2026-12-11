"""Build purified-MPS Gibbs states of the disordered NNN chain (seed 7) at beta=1 into results/tn.
Usage: tn_build.py n,chi,dt,order [...]   e.g. tn_build.py 48,64,0.05,6"""
import sys, time, resource
from gibbs_learn import disordered_nnn_terms
from gibbs_learn.tn import gibbs_mps
for a in sys.argv[1:]:
    n, chi, dt, order = a.split(',')
    n, chi, dt, order = int(n), int(chi), float(dt), int(order)
    terms, _ = disordered_nnn_terms(n)
    t0 = time.time()
    src = gibbs_mps(terms, n, 1.0, chi, dt, order, name="disNNN_s7")
    print(f"n={n} chi={chi} dt={dt} o={order}: {time.time()-t0:.1f}s info={src.info} "
          f"maxrss={resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1e6:.2f}GB", flush=True)
