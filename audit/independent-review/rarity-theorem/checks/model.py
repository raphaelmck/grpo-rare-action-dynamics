"""Independent model code for the rarity-theorem review. CPU only.
Written from the model definition, not from the project's flow.py.
Action 0 is the miss H (the corner). Action K-1 is the rare winner M. The rest are competitors.
State y_i = log(p_i/p_0), i=1..K-1. Update dy = Gram @ g[1:], g = sampled score-coefficient vector.
"""
import itertools, math
import numpy as np
from scipy.integrate import solve_ivp

def groups(rew, G=8, eps=1e-4, normalize=True):
    """All count vectors, multinomial weights, and R[c,i] = n_i A_i / G."""
    K=len(rew); rew=np.asarray(rew,float)
    N=np.array([c for c in itertools.product(range(G+1),repeat=K) if sum(c)==G])
    W=np.array([math.factorial(G)/math.prod(math.factorial(x) for x in c) for c in N])
    d=rew-(N@rew/G)[:,None]
    sd=np.sqrt((N*d*d).sum(1)/(G-1))[:,None]
    A=d/(sd+eps) if normalize else d*G/(G-1)
    A[N.max(1)==G]=0
    return N,W,N*A/G

def probs(y):
    z=np.r_[0.,y]; z=z-z.max(); e=np.exp(z); return e/e.sum()

def drift(p,tab,kappa=0.,q=None):
    N,W,R=tab
    g=(W*np.prod(p[None,:]**N,axis=1))@R      # E[n_i A_i/G]; sums to zero
    if kappa: g=g+kappa*(q-p)                 # E of the sampled k3 score
    return g

def popdrift(p,rew):
    """Infinite-group limit with population-SD normalization."""
    d=rew-p@rew; return p*d/np.sqrt(p@(d*d))

def hit(p0,Gram,tab=None,kappa=0.,level=.1,tmax=1e40,rew_pop=None,natural=False,ref=None):
    """First time (learning-rate units) the mean flow has p_M=level; inf if none before tmax.
    Integrates along arc length s in logit space, with time carried as a state: dt/ds = 1/|dy/dt|."""
    p0=np.asarray(p0,float); q=p0 if ref is None else np.asarray(ref,float)
    def f(s,z):
        p=probs(z[:-1])
        g=popdrift(p,rew_pop) if rew_pop is not None else drift(p,tab,kappa,q)
        if natural: v=g/p; v=v[1:]-v[0]
        else: v=Gram@g[1:]
        n=math.sqrt(v@v); return np.r_[v/n,1/n]
    ev=lambda s,z: math.log(probs(z[:-1])[-1]/level)
    ev.terminal=True; ev.direction=1
    late=lambda s,z: z[-1]/tmax-1
    late.terminal=True
    y0=np.log(p0[1:]/p0[0]); at=np.r_[np.full(len(y0),1e-10),1e-8]
    s=solve_ivp(f,[0,1e6],np.r_[y0,0.],method='LSODA',events=[ev,late],rtol=1e-9,atol=at,max_step=1.)
    assert s.status==1,s.message
    return s.y[-1,-1] if len(s.t_events[0]) else math.inf

def gram3(lam,A=2.,C=2.): return np.array([[A,lam*A],[lam*A,C]])
def slopes(rhos,T): return np.diff(np.log(T))/np.diff(np.log(1/np.asarray(rhos)))
