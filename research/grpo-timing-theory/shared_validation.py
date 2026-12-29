"""Independent mean field in four log odds and a finite-limit comparison.
No GPU files or model dependencies. No extrapolation onto measured time."""
import numpy as np
from scipy.integrate import solve_ivp
from scipy.special import softmax
from shared_check import two,k,alpha,beta,zm,zc
from flow import mult,n,R

def finite(rho,z,r,s,c,lam,omit=False):
    z,r,s,lam=map(np.asarray,(z,r,s,lam))
    p_init=np.stack((1-rho*(r+z),z*rho,r*rho),axis=1)
    ref=np.stack((1-rho*(r+z*s),z*s*rho,r*rho),axis=1)
    if omit: ref=p_init
    # Explicit features, not a reduced clock.
    ax=np.array([np.sqrt(2),0.,0.,0.])
    e=np.sqrt(1.5)*np.array([[0.,np.sqrt(c),np.sqrt(1-c),0.],
                              [0.,np.sqrt(c),0.,np.sqrt(1-c)]])
    feat=np.array([[np.zeros(4),ax,lam[i]*ax+e[i]] for i in (0,1)])
    def prob(w):
        return softmax(np.log(p_init)+feat@w,axis=1)
    def field(theta,w):
        p=prob(w)
        weights=mult*np.prod(p[:,None,:]**n,axis=2)
        pen=k*(ref-p)
        if omit: pen[:,1]=0.
        g=weights@R+pen
        g-=g.sum(axis=1,keepdims=True)*p
        return np.einsum('ij,ijk->k',g,feat)/(2*rho)
    def event(theta,w):
        return prob(w)[:,2].mean()-.1
    event.terminal=True
    sol=solve_ivp(field,[0,20],np.zeros(4),method='DOP853',events=event,atol=1e-12,rtol=1e-10)
    assert sol.status==1
    return sol.t[-1]

def limit(z,r,s,c,lam,omit=False,stop=100.):
    # Independent vector equation, without integrating X as a state.
    z,r,s,lam=map(np.asarray,(z,r,s,lam))
    ker=1.5*np.array([[1.,c],[c,1.]])
    def rhs(total,y):
        u=y[0]
        j=np.array([y[1],total-y[1]])
        x=2*(-u+lam@j)
        f=np.exp(x)
        h=r*((beta-k)*np.exp(lam*x+ker@j)+k)
        v=z*(alpha*f+(0 if omit else k*(f-s)))
        return np.array([v.sum(),h[0],2.])/h.sum()
    sol=solve_ivp(rhs,(0,stop),np.zeros(3),method='DOP853',rtol=1e-11,atol=1e-13)
    assert sol.success
    return sol.y[2,-1]

if __name__=='__main__':
    # Different allocations with identical weighted sum.
    s1=(.5,.5)
    s2=(.5+.4*zc/zm,.1)
    print('scales c lambda omit limit and full-field times at rho=.005,.0001,.000001')
    for c,lam in [(0.,(.5,.5)),(.5,(.5,.5)),(.5,(.3,.5)),(1.,(.45,.25))]:
        times=[]
        for s,omit in [(s1,False),(s2,False),((1.,1.),False),((1.,1.),True)]:
            args=((zm,zc),(1.3,.7),s,c,lam,omit)
            T=limit(*args)
            times.append(T)
            np.testing.assert_allclose(T,limit(*args,stop=65),rtol=1e-9)
            if lam==(.5,.5):
                other=two((zm,zc),(1.3,.7),s,c,omit=omit).y[3,-1]
                np.testing.assert_allclose(T,other,rtol=1e-8)
            vals=[finite(rho,*args) for rho in (.005,.0001,1e-6)]
            print(s,c,lam,omit,*(f"{t:.8f}" for t in [T,*vals]))
            assert abs(vals[-1]/T-1)<.001
        assert times[2]<times[0]
        np.testing.assert_allclose(times[0],times[1],rtol=1e-9)
    print('All heterogeneous checks passed')
