"""E5, added after the holdout and E1(full arm) were seen: is the effect visible at short horizons? pstar=.5."""
from theory import *
M=Model()
for i,r in enumerate((.1,.05)):
    c=4/(1+4*r); eta=4*r*r/M.a; sd=math.sqrt(M.sig2*eta)
    for x in (.25,):
        L=M.logbudget(r,c,eta,x); l=M.l0(r,c)
        print(f'# rho={r} lambda={1+c*r:.4f} logbudget={L:.4f} groups={math.expm1(L)/eta:.3g} l(0)={l:.5f} exact {norm.cdf((l-1)/sd-x):.4f} first-order .7558 control .4013')
        for lone in (0,1): print(f'2 .25 1 2 1.7 .3 0 {r} {c*r:.12g} {eta:.12g} {L:.10g} .5 {lone} {8100+2*i+lone} 400000')
