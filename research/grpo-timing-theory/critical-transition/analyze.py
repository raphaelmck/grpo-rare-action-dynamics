"""Outer distribution and joint centering checks. No fit to the sampled paths."""
import numpy as np
from scipy.special import ndtr
from scipy.integrate import solve_ivp
def cdf(S,step):
    q=np.exp(-step)
    t=np.array(S,ndmin=1,dtype=float)*4/step
    # Fixed q<=exp(-.25). Truncation at 220 for the infinite products.
    qq=np.r_[1.,np.cumprod(1-q**np.arange(1,221))]
    coeff=np.array([(-1)**j*q**(j*(j+1)/2)/qq[j]/qq[-1] for j in range(28)])
    return 1-np.exp(-t[:,None]/q**np.arange(28))@coeff
def clock(z,c):
    return z if c==0 else -np.expm1(-c*z)/c
def center(rho,c):
    # l' expressed for L(u)=exp(delta*u)*l(u), with terminal L(infty)=D.
    delta=c*rho;d=(1-delta)/2;r=1-d;D=2*d/(.25*c)
    def derivative(u,L):
        V=(delta*u-np.log(L[0]))/d
        F=.25/(.75-rho)*np.exp(-u+r*V)
        M=rho/(.75-rho)*np.exp(-(1+delta)*u+V)
        return delta*(L[0]-D*(1+F)/(1+M))
    return solve_ivp(derivative,[90.,0.],[D],method='DOP853',atol=2e-13,rtol=2e-13).y[0,-1]
if __name__=='__main__':
    X=np.genfromtxt('outer.csv',names=True,delimiter=',')
    assert len(X)==110592
    print('G step c rho | event forecast observed | F(.25) forecast observed | CDF sup including failure')
    for G in [2,8]:
      for step in (1.,.25):
        for c in (-4.,0.,2.,4.,6.):
          for r in (.02,.005,.00125):
            a=X[(X['G']==G)&(X['step']==step)&(X['rho']==r)&(X['c']==c)]
            if not len(a):continue
            assert len(a)==4096 and np.array_equal(a['event']==1,np.isfinite(a['w']))
            y=np.sort(a['w'][a['event']==1])
            hi=cdf(1/c,step)[0] if c>0 else 1.
            z=cdf(clock(.25,c),step)[0]
            t=cdf(clock(y,c),step)
            err=max(abs(t-np.arange(1,len(y)+1)/len(a)).max(),abs(t-np.arange(len(y))/len(a)).max(),
                    abs(hi-len(y)/len(a)))
            print(G,step,c,r,' '.join('%.5f'%v for v in [hi,len(y)/len(a),z,np.mean(a['w']<=.25),err]))
    B=np.genfromtxt('inner.csv',names=True,delimiter=',')
    print('rho c step/rho^2 | measured, unshifted, first order, centered, center')
    for r,c,s,n,k in B:
        f=4/c
        t=center(r,c)
        print('%.5g %.5g %.3g'%(r,c,s/r**2),' '.join('%.6f'%x for x in
              [k/n,ndtr((f-1)/np.sqrt(s/2)),ndtr((f-1-8*r/3)/np.sqrt(s/2)),ndtr((t-1)/np.sqrt(s/2)),t]))
    print('rho c step/rho^2 | measured, lone-race, center')
    for r,c,s,n,k in B:
        naive=(1-c*r)*4/c
        print('%.5g %.5g %.3g'%(r,c,s/r**2),' '.join('%.6f'%x for x in
              [k/n,ndtr((naive-1)/np.sqrt(s/2)),ndtr((center(r,c)-1)/np.sqrt(s/2))]))
    print('Finite budget: rho, x, observed, asymptotic, centered')
    for r,c,s,x,L,n,k in np.genfromtxt('budget.csv',names=True,delimiter=','):
        print(r,x,round(k/n,5),round(ndtr(-2/3-x),5),round(ndtr((center(r,c)-1)/np.sqrt(s/2)-x),5))
