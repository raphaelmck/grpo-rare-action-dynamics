"""Checks for distinct-reference equations. Run from this directory with -B."""
from itertools import product
from pathlib import Path
from hashlib import sha256
import numpy as np
from anchor_flow import MAX,COPY,ARMS,penalty,constants,critical,flow,joint
from flow import r as rewards,means,run

assert sha256(Path("PREDICTIONS.md").read_bytes()).hexdigest()=="99cd6b0ad4766310cc56f5661326ab03909cfc02b665bf8de422d952e141744f"
print("Original prediction hash unchanged")
ids=np.array(list(product(range(3),repeat=8)))
eye=np.eye(3)[ids]
sample=rewards[ids]
adv=(sample-sample.mean(1,keepdims=True))/(sample.std(axis=1,ddof=1,keepdims=True)+.0001)
adv[ids.max(axis=1)==ids.min(axis=1)]=0.
b,rho=MAX
worst=0.
for p in (np.array([.98,.019,.001]),np.array([.8999,.0001,.10]),np.array([.49,.44,.07])):
    probs=np.prod(p[ids],axis=1)
    negal,be=means(p)
    for k,s,r in [(k,s,1.) for k,s in ARMS.values()]+[(.04,.003,2.),(.1,0.,.7)]:
        f=b if s is None else s*b
        q=np.array([1-f-r*rho,f,r*rho])
        kl=k*(q/p-1)
        if s is None: kl[1]=0.
        direct=probs@((eye-p)*(adv+kl[ids])[:,:,None]).mean(axis=1)
        g=np.array([-p[1]*negal-p[2]*be,p[1]*negal,p[2]*be])+penalty(p,b,rho,k,s,r)
        u=p[1]*(-negal+k)-(0 if s is None else k*s*b)
        v=p[2]*(be-k)+k*r*rho
        if s is None:
            u=p[1]*(-negal-k*(b-p[1]))
            v+=k*p[2]*(b-p[1])
        worst=max(worst,np.max(abs(direct-g)),np.max(abs(direct[1:]-[-u,v])))
assert worst<1e-12
print("21 ordered-draw checks of full/omitted terms, max error",worst)

for b,rho in (MAX,COPY):
    for name,(k,s) in ARMS.items():
        ls=flow(b,rho,k,s)
        dop=flow(b,rho,k,s,method="DOP853")
        np.testing.assert_allclose(ls.t[-1],dop.t[-1],rtol=2e-7)
        if s is not None:
            np.testing.assert_allclose(ls.t[-1],run(b,rho,k,anchor=s*b)[0],rtol=2e-7)
print("Two ODE solvers, original implementation for unmasked arms: passed")

for o in (0.,.25):
    gamma=2/(1-o)
    for K,delta in ((0,0),(1000,0),(0,50),(1000,50)):
        rho=1e-6
        k=max(K*rho**gamma,delta*rho**(gamma-1))
        s=K*rho**gamma/k if k else 1.
        ratio=flow(MAX[0],rho,k,s,o=o).t[-1]*rho**gamma/critical(MAX[0],K,delta,o)
        assert abs(ratio-1)<.0002
    for z in (.2,COPY[0]/COPY[1],MAX[0]/MAX[1]):
        for name in 'AOD':
            k,s=ARMS[name]
            rho=1e-6
            ratio=flow(z*rho,rho,k,s,o=o).t[-1]*rho/joint(z,k,s,o)
            print('joint',o,z,name,ratio)
            assert abs(ratio-1)<.002
    assert joint(.2,.1,1.,o)>joint(.2,.1,None,o)
print("Critical and jointly rare flow limits: passed")

for r in (.5,1.,2.):
    for name in 'ABC':
        k,s=ARMS[name]
        _,_,lead,c=constants(MAX[0],k,s,r)
        def rem(rho):
            return flow(MAX[0],rho,k,s,r).t[-1]-lead/rho
        estimated=(rem(1e-6)-rem(1e-5))/np.log(10.)
        print('correction',r,name,c,estimated)
        assert abs(estimated/c-1)<.015
for s in (None,1e-15):
    vals=[]
    for rho in (1e-5,1e-7,1e-9,1e-11):
        T=flow(MAX[0],rho,.1,s).t[-1]
        vals.append(1.5*.1*rho*T-np.log(.1/np.sqrt(.1*((s or 0.)+rho))))
    print('direct additive residual',s,vals)
    assert np.ptp(vals)<1.
print("All anchor checks passed")
