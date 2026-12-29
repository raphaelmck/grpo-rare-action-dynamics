"""Sampled-k3 spikes: is there a floor on f before the hit? What happens at large fixed eta?
Also permanent-loss probability when lam_eff>1, and lam robustness of the hit/establish split."""
import numpy as np
from model import *
rew=np.array([0,-1.7,.3]); tab=groups(rew); N,W,R=tab; b=.06807; G=8; look={tuple(n):i for i,n in enumerate(N)}
def path(rho,kap,eta,Gm,rng,steps):
    p0=np.array([1-b-rho,b,rho]); y=np.log(p0[1:]/p0[0]); fmin=1;fmax=0;hmin=1
    for t in range(steps):
        p=probs(y); fmin=min(fmin,p[1]);fmax=max(fmax,p[1]);hmin=min(hmin,p[0])
        if p[2]>=.1: return t,fmin,fmax,hmin
        if 8*(1-p[0])<1e-9: return -2,fmin,fmax,hmin
        n=rng.multinomial(8,p/p.sum()); d=kap*n*(p0/p-1)/8 if kap else 0*p
        g=R[look[tuple(n)]]+d-p*d.sum(); y=y+eta*Gm@g[1:]
    return -1,fmin,fmax,hmin
Gm=gram3(.5); rho=.005
print('floor: smallest F-draw-neutral f = kappa b/(alpha(1 draw)+kappa); observed min f before hit')
for kap in (.1,):
    for eta in (.05,.2,.5,1.,2.,3.):
        o=[path(rho,kap,eta,Gm,np.random.default_rng([7,i]),int(6000/eta)) for i in range(100)]
        t=np.array([x[0] for x in o]); ok=t>=0
        print(f'kappa={kap} eta={eta}: neutral f {kap*b/(2.4744+kap):.5f} min f {min(x[1] for x in o):.5f} max f {max(x[2] for x in o):.4f} min h {min(x[3] for x in o):.2e} unhit at eta*t=6000: {(~ok).sum()}/100 median {np.median(t[ok])*eta if ok.any() else np.nan:.1f} mean(hit) {t[ok].mean()*eta:.1f}')
print('kappa=0 at the same eta (no spikes)')
for eta in (.05,1.,3.):
    o=[path(rho,0,eta,Gm,np.random.default_rng([8,i]),int(6000/eta)) for i in range(100)]; t=np.array([x[0] for x in o])
    print(eta,'unhit',(t<0).sum(),'median',np.median(t)*eta,'mean',t.mean()*eta)
