"""Finite predictions from frozen equations, and an exploratory local moment check."""
import numpy as np
from scipy.special import ndtr
from scipy.integrate import solve_ivp
def inner(rho,b,A,lam,C,eta,N):
    # G=2, standardized. Generalization of the old center solver to different Grams.
    delta=lam-1
    r=A*lam/C; d=1-r; omega=1-r*delta/d
    assert delta>0 and omega>0
    f0=b/(1-b-rho); m0=rho/(1-b-rho)
    small=eta*A/np.sqrt(8)
    width=np.sqrt(eta*(C-A)/(2*np.sqrt(8)))
    D=d*rho*C/(b*delta*A)
    def derivative(u,L):
        z=max(L[0],1e-30)
        F=f0*np.exp(-omega*u)*z**(-r/d)
        M=m0*np.exp(-omega*u)*z**(-1/d)
        return delta*(L[0]-D*(1+F)/(1+M))
    ans=solve_ivp(derivative,[60/omega,0],[D],method='DOP853',rtol=1e-9,atol=1e-12)
    assert ans.success
    correction=(1+eta*np.asarray(N))**(-delta/omega)
    return ndtr((np.array([ans.y[0,-1],D])[:,None]-1-correction)/width)
def fields(rho,b,A,lam,C,eta,dF,dM,G,mode,arm):
    from math import comb
    counts=[]; co=[]; moves=[]
    gram=np.array([[A,A*lam],[A*lam,C]])
    for i in range(G+1):
        for j in range(G-i+1):
            k=G-i-j
            if max(i,j,k)==G:continue
            u=(-i*dF+j*dM)/G
            s=np.sqrt((i*(-dF-u)**2+j*(dM-u)**2+k*u*u)/(G-1))
            s=[s,s+.0001,1.][mode]
            pair=(1-arm)*i*j*(dF+dM)
            moves.append(eta*gram@np.array([-k*i*dF-pair,k*j*dM+pair])/(s*G**2))
            counts.append((i,j,k));co.append(comb(G,i)*comb(G-i,j))
    return np.array(counts,dtype=float),np.array(co),np.array(moves)
def local(rho,b,A,lam,C,eta,dF,dM,G,mode,arm,N):
    # Propagate the mean-field direction and its local covariance in log(1+n).
    n,c,move=fields(rho,b,A,lam,C,eta,dF,dM,G,mode,arm)
    def rhs(t,w):
        F,M=np.exp(w[:2]); h=1/(1+F+M); p=np.array([F*h,M*h,h])
        prob=c*np.exp(n@np.log(p))
        g=prob@move
        J=(move.T*prob)@(n[:,:2]-G*p[:2])
        V=w[2:].reshape(2,2)
        Q=(move.T*prob)@move-np.outer(g,g)
        return np.r_[g,(J@V+V@J.T+J@V@J.T+Q).ravel()]*np.exp(t)
    def hit(t,w):return w[1]-np.log1p(np.exp(w[0]))+np.log(9.)
    hit.terminal=True
    init=np.r_[np.log([b,rho])-np.log(1-b-rho),np.zeros(4)]
    ans=solve_ivp(rhs,[0,np.log1p(max(N)*10)],init,events=hit,rtol=1e-7,atol=1e-11,method='DOP853')
    assert ans.success
    if not len(ans.t_events[0]):return np.inf,np.nan,np.zeros_like(N,dtype=float)
    t=ans.t[-1];w=ans.y[:,-1]
    normal=np.array([-1/(1+np.exp(-w[0])),1])
    width=np.sqrt(normal@w[2:].reshape(2,2)@normal)/(normal@rhs(t,w)[:2])
    return np.expm1(t),width,ndtr((np.log1p(N)-t)/width)
