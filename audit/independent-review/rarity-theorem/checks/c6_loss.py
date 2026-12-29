"""lam_eff>1: sampled runs can lose M forever; exact no-draw probability along the sampled rival-only process.
P(never draw M)=E prod (1-m_t)^G on the auxiliary process that never draws M (same argument as Solovev 2026, eq. 1)."""
import numpy as np
from model import *
rew=np.array([0,-1.7,.3]); N,W,R=groups(rew); b=.06807; G=8
def nodraw(lam,C,rho,eta,rng,tmax=1e14):
    Gm=gram3(lam,2.,C); y=np.log(np.array([b,rho])/(1-b-rho)); t=0; logS=0
    while t<tmax and logS>-40:
        p=probs(y); f=p[1]/(p[0]+p[1]); lg=G*np.log1p(-f)
        w=np.floor(np.log(rng.random())/lg); w=max(w,0); logS+=G*(w+1)*np.log1p(-p[2]); t+=w+1
        # first non-H exists: draw n_F | n_F>=1
        while True:
            n=rng.binomial(G,f) if G*f>.05 else 1
            if n: break
        i=[k for k in range(len(N)) if N[k][1]==n and N[k][2]==0][0]
        y=y+eta*Gm@R[i][1:]
    return np.exp(logS)
rng=np.random.default_rng(3)
print('mean P(no draw of M up to t=1e14 updates), eta=.05')
for lam,C in ((.5,2.),(.8,2.),(1.2,4.),(1.5,6.)):
    print(lam,{r:round(float(np.mean([nodraw(lam,C,r,.05,rng) for _ in range(60)])),4) for r in (1e-2,1e-3,1e-4)},flush=True)
