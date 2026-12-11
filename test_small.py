import numpy as np, time, sys
from eeb import *
n=int(sys.argv[1]); k=int(sys.argv[2]); beta=float(sys.argv[3]); g=1.0
t0=time.time()
terms=tfim_terms(n,g); H=dense_from_terms(n,terms); rho=gibbs(H,beta); T=pauli_table(rho,n)
print("ED+table",time.time()-t0)
# check table
print("check <Z0Z1>",T[encode(np.array([3,3]+[0]*(n-2)))].real, np.trace(rho@kron_op(n,{0:3,1:3})).real)
pb=EEBProblem(T,n,k)
codes={tuple(d):c for d,c in terms}
htrue=np.array([beta*codes.get(tuple(d),0.0) for d in pb.V])
t0=time.time(); Ht=pb.H_of(htrue)[0]; print("H_of",time.time()-t0)
pb.whiten(); print("dropped",pb.n_dropped,"delta_min",pb.delta_min)
(B,),(res,)=pb.reduce([Ht]); print("antiherm resid true h",res)
print("lambda_min(logDelta+H(h_true)) =",lam_min(pb.logDelta+B)[0])
t0=time.time(); null,w=pb.stationarity_nullspace(); print("null dim",len(null),"gram eigs",w[:5]/w.max(),time.time()-t0)
h0=htrue/np.linalg.norm(htrue); print("overlap of h_true with null space",np.linalg.norm(null@h0))
Hs=pb.H_of(null); Bs,res=pb.reduce(Hs); print("full antiherm resid of null vecs",np.round(res,12))
c,f=maximize_lmin(pb.logDelta,Bs); hstar=c@null
print("max lambda_min",f,"=> mu*",-f)
print("abs err max",np.abs(hstar-htrue).max(),"rel",np.linalg.norm(hstar-htrue)/np.linalg.norm(htrue))
