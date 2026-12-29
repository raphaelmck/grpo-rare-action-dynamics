"""Predictions and command lines for the exploratory checks; written before any of them ran."""
import sys; sys.path.insert(0,'../benchmark')
from theory import *; import law
N=norm.cdf; X=.25
print('H  holdout rho=.01: exact centre .7334, first-order centre',round(N(4/(3*math.sqrt(2))-X),4),', control .4013')
print('E1 probit(full)-probit(control): exact centre 0.8731, first order 0.9428')
cmds=[]
print('E2 general G: matched coupling delta=4rho/(1+4rho), a*eta=4rho^2, x=.25; lone-only control forecast .4013 in every row')
from scipy.optimize import brentq as br
g0=math.exp(br(lambda lg:Model(G=8,rew=(0,-1.,math.exp(lg))).Ib(),-2,1))
for gr in (.3/1.7,g0,5.):
    mod=Model(G=8,rew=(0,-1.,gr))
    for rho in (.02,.01):
        c=4/(1+4*rho); eta=4*rho**2/mod.a; sd=math.sqrt(mod.sig2*eta); l=mod.l0(rho,c); L=mod.logbudget(rho,c,eta,X)
        print(f'   gap ratio {gr:.4f} rho {rho}: c*Ib={mod.cstar*mod.Ib():+.4f} exact {N((l-1)/sd-X):.4f} first-order {N(rho*mod.cstar*mod.Ib()/sd-X):.4f}')
        for lone in (0,1): cmds.append(f'8 .25 1 2 1 {gr:.10f} 0 {rho} {c*rho:.12g} {eta:.12g} {L:.10g} .1 {lone} {5200+len(cmds)} 16384')
print('E3 steps far below rho^2, G=2, rho=.02, c chosen so that the FIRST-ORDER centre is exactly 1 (so first order says .4013)')
mod=Model(); rho=.02; K=mod.K(); c=mod.cstar/(1-rho*K); l=mod.l0(rho,c)
for h in (4,.1,.01):
    s1=h*rho**2; eta=s1/mod.a; sd=math.sqrt(mod.sig2*eta); L=mod.logbudget(rho,c,eta,X)
    print(f'   s1/rho^2={h}: c={c:.6f} l(0)={l:.6f} exact {N((l-1)/sd-X):.4f}  first-order .4013'); cmds.append(f'E3 0 {rho} {c*rho:.12g} {s1:.12g} {L:.10g} 0 {6300+len(cmds)} {4096}')
print('E4 fixed step, G=8, project constants A=2 C=3 b=.06807 eps=1e-4 eta=1: my frozen benchmark law P(S<1/c), and P(S<1/c (1-e^{-c rho L})) at the finite budget')
for c in (4,7.35,12):
    for rho in (.01,.0025):
        s0,th=law.params(1.,lam=1+c*rho); s00,th0=law.params(1.); L=min(640.,12/(c*rho))
        print(f'   c={c} rho={rho} L={L:.4g}: eventual {law.est(c,s00,th0):.4f}  at budget {1-law.sf((1-math.exp(-c*rho*L))/c,s00,th0)[0]:.4f}'); cmds.append(f'8 .06807 2 3 1.7 .3 1e-4 {rho} {c*rho:.12g} 1 {L:.8g} .1 0 {7400+len(cmds)} 100000')
open('../results/exploratory_commands.txt','w').write('\n'.join(cmds)+'\n')
