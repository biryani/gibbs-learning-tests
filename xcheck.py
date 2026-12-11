import numpy as np, time
from eeb import *
from ffeval import FFEvaluator
n=12; g=1.0; beta=2.0; k=3
terms=tfim_terms(n,g); T=pauli_table(gibbs(dense_from_terms(n,terms),beta),n)
ev=FFEvaluator(n,g,beta,k+1)
rng=np.random.default_rng(1)
P=geometrically_local(n,k); Pe=geometrically_local(n,k+1)
A=P[rng.integers(0,len(P),20000)]; B=Pe[rng.integers(0,len(Pe),20000)]
dig,e=mul(A,B)
t=time.time(); v=ev(dig); print("ff eval",time.time()-t, "max err vs ED", np.abs(v-T[encode(dig)]).max())
