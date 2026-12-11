import numpy as np, time
from functools import reduce
from ff import *
PA=[np.eye(2),np.array([[0,1],[1,0]]),np.array([[0,-1j],[1j,0]]),np.diag([1.,-1])]
N=10; g=1.0; beta=1.3
def full(ops):  # dict site->mu
    return reduce(np.kron,[PA[ops.get(i,0)] for i in range(N)])
H=sum(-full({l:3,l+1:3}) for l in range(N-1)) + sum(-g*full({l:1}) for l in range(N))
w,V=np.linalg.eigh(H); p=np.exp(-beta*(w-w[0])); p/=p.sum(); rho=(V*p)@V.conj().T
def ed(ops): return np.trace(rho@full(ops))
ff=TFIMGibbs(N,g,beta)
rng=np.random.default_rng(0)
# contiguous window
s0,n=2,4; tab=ff.contiguous_table(s0,n); err=0
for idx in rng.integers(0,4**n,300):
    d=string_digits(idx,n); err=max(err,abs(tab[idx]-ed({s0+l:int(d[l]) for l in range(n)})))
print("contiguous max err",err)
# glued windows with gap, both orders of placement
for (f0,nF,s0,nS) in [(1,2,5,3),(0,3,6,4),(2,2,4,3),(1,1,8,2)]:
    tab=ff.glued_table(f0,nF,s0,nS); err=0; nz=0
    for idx in rng.integers(0,4**(nF+nS),400):
        d=string_digits(idx,nF+nS); ops={f0+l:int(d[l]) for l in range(nF)}; ops.update({s0+l:int(d[nF+l]) for l in range(nS)})
        v=ed(ops); nz+=abs(v)>1e-6; err=max(err,abs(tab[idx]-v))
    print("glued",(f0,nF,s0,nS),"max err",err,"nonzero sampled",nz)
# odd-odd specific
tab=ff.glued_table(1,2,6,2); idx=3+4**2*3  # Z_1 Z_6
print("Z1Z6 ff",tab[idx],"ed",ed({1:3,6:3}))
A=rng.normal(size=(8,8))+1j*rng.normal(size=(8,8)); A=A-A.T
print("pfaffian^2 vs det",pfaffian(A)**2,np.linalg.det(A), "dp:",all_subset_pf(A)[255])
