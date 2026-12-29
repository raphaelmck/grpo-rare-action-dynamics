"""Enumerate all groups. Time is integrated learning rate."""
import numpy as np
from math import comb
from scipy.integrate import solve_ivp
from scipy.optimize import brentq
from scipy.special import softmax

G = 8
n = np.array([(G-i-j, i, j) for i in range(G+1) for j in range(G-i+1)])
mult = np.array([comb(G,i)*comb(G-i,j) for _,i,j in n])
r = np.array([0.,-1.7,.3])
d = r - (n@r/G)[:,None]
adv = d / (np.sqrt((n*d*d).sum(axis=1)/(G-1))[:,None]+.0001)
adv[n.max(axis=1)==G] = 0.
R = n*adv/G

def means(p):
    # E[advantage | draw i], including the continuous extension to zero
    return np.array([np.sum(mult*R[:,i]*np.prod(p**np.maximum(n-np.eye(3,dtype=int)[i],0),axis=1)) for i in (1,2)])

def asym(b,k,overlap=0):
    f = brentq(lambda f: f*means(np.array([1-f,f,0]))[0]+k*(b-f),0,b,xtol=1e-16)
    beta = means(np.array([1-f,f,0]))[1]
    lam = (1+overlap)/2
    H = (f/b)**lam*((1-f)/(1-b))**(1-lam)
    D = 2*(1-lam**2)
    return f,beta,H,np.log1p(k/(H*(beta-k)))/(D*k)

def run(b,rho,k,overlap=0,k2=False,anchor=None):
    q = np.array([1-b-rho,b,rho])
    ref = q if anchor is None else np.array([1-anchor-rho,anchor,rho])
    def prob(z):
        return softmax([0.,z[0],z[1]])
    def fun(t,z):
        p = prob(z)
        g = (mult*np.prod(p**n,axis=1))@R
        if k2:
            l = np.log(ref/p)
            g += k*p*(l-p@l)
        else:
            g += k*(ref-p)
        return [2*g[1]+(1+overlap)*g[2],(1+overlap)*g[1]+2*g[2],G*p[2]]
    def hit(t,z):
        return prob(z)[2]-.1
    hit.terminal=True
    z = [*np.log(q[1:]/q[0]),0.]
    s = solve_ivp(fun,[0,1e12],z,method='LSODA',events=hit,rtol=1e-10,atol=1e-12,dense_output=True)
    assert s.status == 1
    T = s.t[-1]
    return T,s.sol(min(120,T))[2],s.y[2,-1]

if __name__=='__main__':
    b=.06807
    print('k f* beta H limit(rho T)')
    for k in (.001,.01,.03,.1,.2,.5,1.):
        print(k,*asym(b,k))
    print('overlap rho k T exposure(min(120,T)) exposure(T) rho*T')
    for o in (0.,.25):
        for rho in (.01,.005,.0025,.00125,.000625,.0003125,.00015625):
            for k in (0.,.001,.01,.1):
                T,E,F = run(b,rho,k,o)
                print(o,rho,k,*(f'{x:.7g}' for x in (T,E,F,rho*T)))
    print('k2 at rho=.005')
    for k in (.001,.01,.1):
        print(k,*run(b,.005,k,k2=True))
    print("k anchor_scale T exposure(min(120,T)) exposure(T)")
    for k,scale in ((.01,1),(.1,.1),(.1,1),(.1,2)):
        print(k,scale,*run(b,.005,k,anchor=b*scale))
