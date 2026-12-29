"""Closed-form predictions. Written and frozen before the sampled-process runs (see predictions.txt)."""
import math, numpy as np
B0=.06807
def lone(gap,G=8,eps=1e-4,norm=True):
    """|group-averaged advantage coefficient| of a lone outlier with reward gap `gap` to the other G-1 draws."""
    return (1-1/G)*gap/(G*(gap/math.sqrt(G)+eps)) if norm else (1-1/G)*gap/G
def params(eta,A=2.,C=3.,G=8,rF=-1.7,rM=.3,b=B0,norm=True,eps=1e-4,lam=1.):
    a1=A*eta*lone(-rF,G,eps,norm); th=(C-A*lam)*eta*lone(rM,G,eps,norm)
    return b*a1, th                         # scale s0=b a1 and theta; S = s0 sum_j exp(-theta j) E_j
def sf(s,s0,th):
    """P(S>s). Alternating q-series for theta not small; otherwise Laplace inversion (Talbot)."""
    s=np.atleast_1d(np.asarray(s,float)); q=math.exp(-th); out=np.empty_like(s)
    for i,v in enumerate(s):
        if v<=0: out[i]=1; continue
        if not np.isfinite(v): out[i]=0; continue
        if th>=.7:
            lp=sum(math.log1p(-q**k) for k in range(1,2000) if q**k>1e-18); t=0.; lj=0.
            for j in range(200):
                if j: lj+=math.log1p(-q**j)
                e=-j*(j+1)/2*th-lj-lp-v/(s0*q**j)
                t+=(-1)**j*math.exp(e) if e>-700 else 0
            out[i]=t
        else:
            # P(S<=v): inverse Laplace of prod 1/(1+s mu_j)/s, fixed Talbot
            M=40; r=2*M/(5*v); mu=s0*q**np.arange(int(45/th)+1)
            L=lambda z: np.exp(-np.log1p(z*mu).sum())/z
            k=np.arange(1,M); a=k*np.pi/M; z=r*a*(1/np.tan(a)+1j); sg=a+(a/np.tan(a)-1)/np.tan(a)
            val=r/M*(.5*np.exp(r*v)*L(complex(r)).real+sum((np.exp(v*zz)*L(zz)*(1+1j*g)).real for zz,g in zip(z,sg)))
            out[i]=1-val
    return out
def est(c,s0,th): return 1. if c<=0 else float(1-sf(1/c,s0,th)[0])      # limiting establishment probability
def disc(c,s0): return 1. if c<=0 else 1-math.exp(-1/(c*s0))              # limiting discovery probability
def draw(n,s0,th,rng):
    J=int(45/th)+1; o=np.zeros(n)
    for j in range(J): o+=s0*math.exp(-th*j)*rng.exponential(size=n)
    return o
