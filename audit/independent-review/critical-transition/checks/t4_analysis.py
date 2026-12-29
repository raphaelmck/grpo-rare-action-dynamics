"""Analysis of the runs. The composite row is post hoc: P(Z_eta < P*l(0)), i.e. the fixed-step law with the finite-rarity center."""
import sys,re; sys.path.insert(0,'../benchmark')
from theory import *; import law
P=norm.ppf
def rd(fn): return [l for l in open(fn) if 'frac' in l]
def num(l,k): return float(re.search(r'\b%s (\S+)'%k,l).group(1))
h=rd('../results/holdout.txt'); a,b=[num(l,'frac') for l in h]
print(f'HOLDOUT full {a:.4f} (.7334, err {a-.7334:+.4f}) control {b:.4f} (.4013, err {b-.4013:+.4f}) diff {a-b:.4f} se {math.hypot(num(h[0],"se"),num(h[1],"se")):.4f} PASS={abs(a-.7334)<=.05 and abs(b-.4013)<=.05 and a-b>.2}')
print(f'   first-order .7558 would also pass: err {a-.7558:+.4f}; z vs exact {(a-.7334)/num(h[0],"se"):+.2f}, z vs first order {(a-.7558)/num(h[0],"se"):+.2f}')
print('   power at 2,048 paths to separate .7334 from .7558: %.2f SE'%(.0224/math.sqrt(.7334*.2666/2048)))
x=rd('../results/exploratory.txt')
def pd(l1,l2):
    p,q=num(l1,'frac'),num(l2,'frac'); d=P(p)-P(q); return d,math.hypot(num(l1,'se')/norm.pdf(P(p)),num(l2,'se')/norm.pdf(P(q)))
d,s=pd(x[0],x[1]); print(f'E1 full {num(x[0],"frac"):.5f} control {num(x[1],"frac"):.5f} probit diff {d:.4f} se {s:.4f}: z vs exact .8731 {(d-.8731)/s:+.1f}, vs first order .9428 {(d-.9428)/s:+.1f}')
d,s=pd(h[0],h[1]); print(f'   same statistic on the 4,096-path holdout {d:.4f} se {s:.4f}')
print('E4 fixed step at project constants: observed | limit law | composite with l(0) (post hoc)')
M=Model(G=8,A=2.,C=3.,b=.06807,eps=1e-4)
for l in x[-6:]:
    r=num(l,'rho'); c=num(l,'delta')/r; s0,th=law.params(1.); Pm=1/M.cstar
    print(f'   c={c:.3g} rho={r}: {num(l,"frac"):.4f} | {law.est(c,s0,th):.4f} | {1-law.sf(Pm*M.l0(r,c),s0,th)[0]:.4f}   l(0)={M.l0(r,c):.4f}')
try:
    e=rd('../results/e5.txt'); print('E5 (added later) short horizons, pstar .5'); 
    for l in e: print('   ',re.sub(r'seed.*hits \d+ ','',l.strip()))
except FileNotFoundError: pass
