"""POST-VERDICT check of generality/CORE.md section 3: rho log(1+T) => b a1 sum_j exp(-j(1-B/C)a2) E_j at slope one.
Own event-chain code: all-H groups skipped with exact geometric waits, full mixed groups sampled."""
import numpy as np
from model import *
tab=groups([0,-1.7,.3]); N,W,R=tab; b=.06807; G=8; A,B,C=2.,2.,3.; Gm=np.array([[A,B],[B,C]]); look={tuple(n):i for i,n in enumerate(N)}
def one(rho,eta,rng):
    y=np.log(np.array([b,rho])/(1-b-rho)); logT=-np.inf
    while True:
        p=probs(y); 
        if p[2]>=.1: return np.logaddexp(0,logT+np.log(eta))
        e=p[1]+p[2]; lq=np.log(-np.expm1(G*np.log1p(-e)))           # prob. of a group that is not all H
        logT=np.logaddexp(logT,np.log(rng.exponential())-lq if lq<-20 else np.log(rng.geometric(np.exp(lq))))
        # first non-H position is uniform up to O(e); sample exactly by the truncated geometric
        w=np.exp(np.arange(G)*np.log1p(-e)); j=rng.choice(G,p=w/w.sum())
        s=[rng.random()<p[1]/e]; n=np.array([j,int(s[0]),int(not s[0])])
        n=n+rng.multinomial(G-1-j,p/p.sum()); y=y+eta*Gm@R[look[tuple(n)]][1:]
i1=look[(7,1,0)]; i2=look[(7,0,1)]
for eta in (.2,1.):
    a1=-A*eta*R[i1][1]; a2=C*eta*R[i2][2]; d=1-B/C
    print(f'eta={eta} predicted mean {b*a1/(1-np.exp(-d*a2)):.4f} sd {b*a1/np.sqrt(1-np.exp(-2*d*a2)):.4f}')
    for rho in (.01,.003,.001):
        x=np.array([rho*one(rho,eta,np.random.default_rng([5,k])) for k in range(400)]); print(f'   rho={rho}: mean {x.mean():.4f} +- {x.std()/20:.4f} sd {x.std():.4f}',flush=True)
