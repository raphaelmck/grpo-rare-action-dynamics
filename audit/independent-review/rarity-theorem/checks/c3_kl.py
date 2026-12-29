"""Positive penalty: crossover function, T_*, negative overlap, constants."""
import numpy as np
from scipy.special import beta as Beta
from scipy.integrate import quad
from scipy.optimize import brentq
from model import *
rew=[0,-1.7,.3]; tab=groups(rew); b=.06807
a0=-drift(np.array([1-1e-9,1e-9,0]),tab)[1]/1e-9; b0=drift(np.array([1-1e-9,0,1e-9]),tab)[2]/1e-9
print('A. kappa=0 tabular constant (1-b) b a0/(6 b0^2)=',(1-b)*b*a0/(6*b0**2))
for r in (1e-3,1e-4,1e-5): print(r,r*r*hit([1-b-r,b,r],gram3(.5),tab))
print('B. fixed kappa: rho T vs log(1+kappa/l)/(D kappa)')
for k in (.03,.1,.3):
    f=brentq(lambda f:-drift(np.array([1-f,f,0]),tab)[1]-k*(b-f),1e-12,b); l=drift(np.array([1-f,f,1e-12]),tab)[2]/1e-12-k
    H=(f/b)**.5*((1-f)/(1-b))**.5; l*=H; pred=np.log(1+k/l)/(1.5*k)
    print(k,'pred',round(pred,5),[round(r*hit([1-b-r,b,r],gram3(.5),tab,k),5) for r in (1e-3,1e-4,1e-5)])
print('C. scale min{rho^-g, 1/(rho kappa^lam)}: T/scale over a wide grid, lam=1/3,1/2,.6')
for lam in (1/3,.5,.6):
    q=[]
    for r in (1e-3,1e-5,1e-7):
        for e in np.linspace(0,1.2/(1-lam),7):
            k=min(.3,r**e*.3); T=hit([1-b-r,b,r],gram3(lam),tab,k); q.append(T/min(r**(-1/(1-lam)),1/(r*k**lam)))
    print(round(lam,3),'min,max ratio',min(q),max(q))
print('D. negative overlap lam=-.5: a small penalty DELAYS the winner')
for r in (1e-3,1e-5):
    print(r,{k:round(hit([1-b-r,b,r],gram3(-.5),tab,k)/hit([1-b-r,b,r],gram3(-.5),tab),3) for k in (1e-4,1e-3,1e-2,.1)})
print('E. effective slopes in the experimentally accessible window')
for k in (0,.1):
    r=np.array([.02,.01,.005,.0025]); print(k,np.round(slopes(r,[hit([1-b-x,b,x],gram3(.5),tab,k) for x in r]),3))
print('F. several competitors with kappa=.1: slope')
for n,rw in ((2,[0,-1.7,-.6,.3]),(3,[0,-1.7,-.6,-1.1,.3])):
    tb=groups(rw); M=np.eye(n+1)+1; r=np.array([1e-3,1e-4,1e-5]); print(n,np.round(slopes(r,[hit([1-b-x]+[b/n]*n+[x],M,tb,.1) for x in r]),3))
