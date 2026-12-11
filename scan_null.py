import numpy as np, sys, time
from eeb import *
n=int(sys.argv[1]); g=float(sys.argv[2])
for beta in [1.0,4.0]:
    terms=tfim_terms(n,g); rho=gibbs(dense_from_terms(n,terms),beta); T=pauli_table(rho,n)
    for k in range(1,5):
        pb=EEBProblem(T,n,k,verbose=False)
        codes={tuple(d):c for d,c in terms}
        u=np.array([codes.get(tuple(d),0.0) for d in pb.V])
        null,w=pb.stationarity_nullspace()
        print(f"beta={beta} k={k} r={pb.r} null dim={len(null)} |proj u|/|u|={np.linalg.norm(null@u)/np.linalg.norm(u):.12f}",flush=True)
