"""Independent direct updates, boundary law and optimizer checks, SciPy/NumPy CPU."""
from pathlib import Path
import numpy as np
from scipy.special import expit
from scipy.stats import ks_2samp
rng=np.random.default_rng(832771)
def direct(l,rho,n=1536):
    # Explicit two-draw samples and feature gradients, no waiting time skips.
    d=np.array([[0.,0.],[2**.5,0.],[l*2**.5,(2-2*l*l)**.5]])
    init=np.log([.85-rho,.15,rho])
    w=np.zeros((n,2))
    t=np.zeros(n,dtype=int)
    streak=t.copy()
    rewards=np.array([0.,-1.7,.3])
    for step in range(1,10001):
        ids=np.flatnonzero(streak<20)
        if not len(ids):break
        p=np.exp(init+w[ids]@d.T)
        p/=p.sum(1,keepdims=True)
        a=(rng.random((len(ids),2,1))>=p.cumsum(1)[:,None,:2]).sum(2)
        pay=rewards[a]
        adv=(pay-pay.mean(1,keepdims=True))
        adv/=np.where(pay[:,0:1]==pay[:,1:2],1,pay.std(1,ddof=1,keepdims=True))
        w[ids]+=.125*(d[a]*adv[:,:,None]).mean(1)
        p=np.exp(init+w[ids]@d.T)
        ok=p[:,2]>=.1*p.sum(1)
        streak[ids]=ok*(1+streak[ids])
        t[ids]=step
    assert min(streak)==20
    return t
def boundary(rho,n=8192):
    # U jumps 1, V jumps 2, r=.5, lambda=1. Time eta=1.
    U=np.zeros(n); V=U.copy(); logt=U.copy()-np.inf
    ids=np.arange(n)
    while len(ids):
        u,v=U[ids],V[ids]
        x=np.log(.15/(.85-rho))-u+.5*v
        y=np.log(rho/(.85-rho))-u+v
        # Effective probability 2h(f+m). Keep waiting times in log space.
        g=np.logaddexp(x,y)
        logq=np.log(2)+g-2*np.logaddexp(0,g)
        # Geometric holding time floor(Exp / -log(1-q)) + 1
        den=-logq.copy()
        idx=logq>-35
        den[idx]=-np.log(-np.log1p(-np.exp(logq[idx])))
        wait=np.log(rng.exponential(size=len(ids)))+den
        idx=wait<35
        wait[idx]=np.log(1+np.floor(np.exp(wait[idx])))
        logt[ids]=np.logaddexp(logt[ids],wait)
        win=rng.random(len(ids))<expit(y-x)
        U[ids]+=~win; V[ids]+=2*win
        x+=np.where(win,1.,-1.)
        y+=np.where(win,2.,-1.)
        ids=ids[y-np.logaddexp(0,x)<-np.log(9)]
    return rho*np.logaddexp(0,logt)
a=np.genfromtxt('paths.csv',dtype=None,encoding='utf8',delimiter=',',names=True,max_rows=65536)
for l in [.25,.5]:
    v=direct(l,.02)
    other=a[(a['rho']==.02)&(a['lambda']==l)]['confirm']
    print('direct vs skip',l,np.median(v),np.median(other),'KS distance',ks_2samp(v,other).statistic)
ref=.15*rng.exponential(size=(65536,36))@np.exp(-np.arange(36))
print('critical limit: mean, sd, 10/50/90%, theoretical mean and sd',
      np.mean(ref),np.std(ref),np.quantile(ref,[.1,.5,.9]),.15/(1-np.exp(-1)),.15/np.sqrt(1-np.exp(-2)))
for r in [.01,.0025,.000625,.00015625]:
    v=boundary(r)
    print('critical',r,np.mean(v),np.std(v),np.quantile(v,[.1,.5,.9]),'KS vs limit',ks_2samp(v,ref).statistic)
basis=np.array([[2.,1.],[.5,2.6]])
for d in [basis,basis@np.array([[2.,-1.],[1.,2.]])/np.sqrt(5)]:
    dx,dy=d
    # Analytic orthogonal rotation has an exactly zero second coordinate in dx.
    d[abs(d)<1e-14]=0.
    print('Gram, sign updates HF HM FM')
    print(d@d.T,np.sign(np.stack([-dx,dy,dy-dx]))@d.T)
# Exhaust 3^G groups, two signed baselines. Check the rates independent of baseline.
import itertools
p=np.array([.78,.2,.02])
pay=np.array([0.,-1.7,.3])
for b in [-5.,0.,2.]:
    a=np.array(list(itertools.product(range(3),repeat=4)))
    score=np.eye(3)[a]-p
    grad=(score*(pay[a]-b)[...,None]).mean(1)
    mean=p[a].prod(1)@grad
    np.testing.assert_allclose(mean,p*(pay-p@pay),atol=1e-13)
    print('baseline, min signed U,V coefficients, expected F,M',b,np.min(-grad[:,1]),np.min(grad[:,2]),mean[1:])
a=np.genfromtxt('critical.csv',names=True,delimiter=',')
for G in [2,8]:
    for r in [.01,.0025,.000625,.00015625]:
        subset=a[(a['G']==G)&(a['rho']==r)]
        assert len(subset)==4096
        v=subset['scaled_log_time']
        print('ordinary',G,r,'mean/sd',round(v.mean(),6),round(v.std(),6),
              'KS',round(float(ks_2samp(v,ref).statistic),5),'abs log/U',
              round(abs(v-subset['scaled_U']).mean(),6))
