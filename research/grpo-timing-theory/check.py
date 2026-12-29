"""CPU consistency tests, independent ordered draws and asymptotic ratios."""
from itertools import product
import numpy as np
from scipy.integrate import solve_ivp
from scipy.special import beta as beta_fn
from flow import R, n, mult, r, means, run, asym

b=.06807
p=np.array([.94,.059,.001])
q=np.array([1-b-.005,b,.005])
ids=np.array(list(product(range(3),repeat=8)))
freq=np.eye(3)[ids]
P=np.prod(p[ids],axis=1)
reward=r[ids]
adv=(reward-reward.mean(1,keepdims=True))/(reward.std(axis=1,ddof=1,keepdims=True)+.0001)
adv[ids.min(1)==ids.max(1)]=0
g=(mult*np.prod(p**n,axis=1))@R
for w,ew in [(q/p-1,q-p),(np.log(q/p),p*(np.log(q/p)-p@np.log(q/p)))]:
    draws=((freq-p)*(adv+.1*w[ids])[:,:,None]).mean(axis=1)
    np.testing.assert_allclose(P@draws,g+.1*ew,atol=1e-13)
    np.testing.assert_allclose(draws.sum(axis=1),0,atol=1e-14)
np.testing.assert_allclose(g[1:],p[1:]*means(p),atol=1e-14)
print('6561 ordered groups vs 45 count states: passed')
alpha,beta=means(np.array([1.,0.,0.]))*[-1,1]
for o in (0.,.25):
    A,C,B=2,2,1+o
    gamma=A/(A-B)
    P0=(A-B)*b*alpha/((C-B)*beta)
    exact=(1-b)/beta*P0**(gamma-1)*beta_fn(C/(C-B),gamma)/(C-B)
    for k in (0,1e3,1e5):
        def system(v,z):
            s=max(0,z[0])
            return [(A-B)*b/beta*(alpha*np.exp(-(C-B)*v)-k*(1-b)*s**gamma*np.exp(-C*v)),
                    (1-b)/beta*s**(gamma-1)*np.exp(-C*v)]
        sol=solve_ivp(system,[0,40],[0,0],atol=1e-14,rtol=1e-11)
        assert sol.success
        I=sol.y[1,-1]
        if k==0:
            np.testing.assert_allclose(I,exact,rtol=1e-8)
        out=[]
        for rho in (.00125,.0003125,.000078125,.00001953125):
            if k*rho**gamma>.1: continue
            T=run(b,rho,k*rho**gamma,o)[0]
            out.append(float(T*rho**gamma/I))
        print('overlap, k, I, scaled times / I:',o,k,I,out)
        assert abs(out[-1]-1)<.03
    coeff=asym(b,.1,o)[-1]
    ratio=run(b,.00001953125,.1,o)[0]*.00001953125/coeff
    print('fixed kappa=.1, scaled time / limiting coefficient',ratio)
    assert abs(ratio-1)<.03
