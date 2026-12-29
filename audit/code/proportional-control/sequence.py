"""Exact multinomial sensitivity of a two-gate sign sequence on shared blocks."""
import numpy as np
from scipy.stats import binom, binomtest,norm
from scipy.optimize import brentq
from math import sqrt
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'reference-bonus'))
import fixtures

N=30
WIN=21


def joint(p,r,corr):
    # p and r are per-block marginal win probabilities, corr is correlation of WIN indicators.
    both=p*r+corr*sqrt(p*(1-p)*r*(1-r))
    mass=np.array([both,p-both,r-both,1-p-r+both])
    if mass.min() < -1e-12:
        raise ValueError("infeasible binary correlation")
    A=np.ones((1,1))
    for _ in range(N):
        B=np.zeros((len(A)+1,len(A)+1))
        for (i,j),prob in zip([(1,1),(1,0),(0,1),(0,0)],mass):
            B[i:i+len(A),j:j+len(A)] += prob*A
        A=B
    target=binom.sf(WIN-1,N,p)
    other=binom.sf(WIN-1,N,r)
    np.testing.assert_allclose([A[WIN:,:].sum(),A[:,WIN:].sum()],[target,other],rtol=0,atol=1e-13)
    ans=A[WIN:,WIN:].sum()
    assert max(0,target+other-1)-1e-12 <= ans <= min(target,other)+1e-12
    if corr==0:
        np.testing.assert_allclose(ans,target*other,atol=1e-13)
    return ans


def gated(d0,dp):
    assert len(d0)==len(dp)==N and np.isfinite(d0).all() and np.isfinite(dp).all()
    g1=fixtures.decision(d0)[0]
    g2=fixtures.decision(dp)[0] if g1==1 else None
    return g1,g2


def signs(w,l):
    return np.r_[np.ones(w),-np.ones(l),np.zeros(N-w-l)]


def test():
    assert gated(signs(21,9),signs(21,9))==(1,1)
    assert gated(signs(20,10),signs(30,0))==(0,None)
    assert gated(signs(0,0),signs(30,0))==(0,None)
    assert gated(signs(9,21),signs(30,0))==(-1,None)
    assert gated(signs(15,5),signs(9,21))==(1,-1)
    assert gated(signs(21,9),signs(0,0))==(1,0)
    assert binomtest(WIN,N).pvalue<=.05<binomtest(WIN-1,N).pvalue
    for p in (.5,.6,.7,.75,.8):
        np.testing.assert_allclose(joint(p,p,1),binom.sf(20,30,p))
    print("PASS original sign routine, ties, reverse, closed gate, joint marginals and bounds")


if __name__=="__main__":
    assert __debug__
    test()
    print('pAB pAP | marginal AB marginal AP | joint at sign correlations 0 .50 .80')
    for p,r in ((.5,.5),(.65,.65),(.70,.70),(.75,.75),(.8,.8),(.75,.65),(.75,.70),(.8,.75)):
        results=[round(binom.sf(20,30,x),5) for x in (p,r)]
        for g in (0,.5,.8):
            if p*r+g*sqrt(p*(1-p)*r*(1-r))>min(p,r):
                results.append("infeasible")
            else:
                results.append(round(joint(p,r,g),5))
        print(p,r,*results)
    print("win probability per contrast giving 80% joint with equal margins, corr 0 .50 .80 1")
    print([round(brentq(lambda p:joint(p,p,g)-.8,.5,.95),5) for g in (0,.5,.8,1)])
    marginal=brentq(lambda p:binom.sf(20,30,p)-.8,.5,.95)
    print("80% marginal win probability, gaussian effect in SD, then SD=.94907916",
          marginal,norm.ppf(marginal),norm.ppf(marginal)*.94907916)
    cost=75+600*.250714+3*3.66214
    print("Cell seconds",cost)
    print("cells steps projection provision scientific ceiling")
    for cells in (30,60,120,150,180):
        print(cells,cells*600,round(cells*cost/3600,5),cells*270/3600,cells*360/3600)
