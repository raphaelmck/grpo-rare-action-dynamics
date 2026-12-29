"""Neutral expected SGD field only. Times are dimensionless, unrelated to neural steps."""
from math import comb, log
import numpy as np
from scipy.special import expit, logit
from scipy.integrate import solve_ivp
from scipy.optimize import brentq

G=8
j=np.arange(G+1)
w=1.7*j*(G-j)/(G*G)/(1.7*np.sqrt(j*(G-j)/(G*(G-1)))+1e-4)
coef=w*np.array([comb(G,int(k)) for k in j])
assert np.all(np.diff(w,2)<0)


def W(f):
    return coef@(f**j*(1-f)**(G-j))


def curve(b,c0,A,B,C,qf,tol):
    assert A*C>B*B and 0<B<min(A,C)
    def field(t,z):
        u,y=z
        f,c=expit(z)
        S=.1*(qf-f)-W(f)
        R=.1*(1-qf)*(c0-c)
        return [(A-2*B*c+C*c*c)*S+(B-c*C)*R,(B-c*C)*S+C*R]
    start=np.array([logit(b),logit(c0)])
    sol=solve_ivp(field,[0,10000],start,method='DOP853',rtol=tol,atol=tol*1e-2,
                  t_eval=[0,1,10,100,1000,10000])
    assert sol.success
    root=brentq(lambda f:.1*(qf-f)-W(f),0,qf)
    assert np.max(np.abs(field(0,[logit(root),logit(c0)])))<1e-10
    return sol.y[1],root


if __name__=="__main__":
    b=.035
    c0=.01
    print('Illustrative b=.035 c0=.01, fixed neutral expected field. A-P y difference')
    print('Gram A B C / initial derivative / t = 0 1 10 100 1000 10000')
    for B in (1.,.02,.01):
        A=C=2.
        slopes=.09*b*(B-c0*C)
        results=[]
        for tol in (1e-10,1e-12):
            a,fa=curve(b,c0,A,B,C,b,tol)
            p,fp=curve(b,c0,A,B,C,.1*b,tol)
            results.append(a-p)
        np.testing.assert_allclose(*results,atol=1e-8,rtol=0)
        if slopes==0:
            assert np.max(abs(a-p))<1e-9
        else:
            assert np.sign((a-p)[1])==np.sign(slopes)
        print(A,B,C,slopes,np.array2string(a-p,precision=7))
    print("Stationary f A/P",fa,fp,"common y",logit(c0))
