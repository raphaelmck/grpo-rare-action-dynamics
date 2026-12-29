"""K depends on how 'excess slope' is measured; c*Ib does not. Also: what happens at K=0."""
from theory import *
M=Model()
print('G=2, b=.25, A=1, C=2. Hold (excess)/rho = c*=4 for three equivalent definitions of excess; print (l(0)-1)/rho and the eta->0 success probability at that rho')
defs={'lambda-1':lambda e:e,'1-1/lambda':lambda e:e/(1-e),'(lambda^3-1)/3':lambda e:(1+3*e)**(1/3)-1}
for name,inv in defs.items():
    print(f'  {name:16s}',[f'rho={r}: {(M.l0(r,inv(4*r)/r)-1)/r:+.4f} -> {int(M.l0(r,inv(4*r)/r)>1)}' for r in (.01,.001,.0002)])
print('Matched comparison full minus ideal race, (l_full(0)-l_ideal(0))/rho, same three definitions')
I=Model(control=True)
for name,inv in defs.items(): print(f'  {name:16s}',[round((M.l0(r,inv(4*r)/r)-I.l0(r,inv(4*r)/r))/r,4) for r in (.01,.001,.0002)])
print('K=0 cases: (l(0)-1)/rho^2 at c=c* (next order decides, so the crossover moves to eta ~ rho^4)')
for nm,mod in (('G=2 b=.5 C/A=2',Model(b=.5)),('G=2 b=.25 C/A=4',Model(C=4.))): print('  ',nm,'K=%.1e'%mod.K(),[round((mod.l0(r,mod.cstar)-1)/r**2,3) for r in (.02,.01,.005)])
print('Tuning needed to see the effect: half-width in lambda, c* rho sigma sqrt(eta), and horizon at x=.25, coupling delta=4rho/(1+4rho), a eta=4rho^2')
for r in (.05,.02,.01,.0025):
    c=4/(1+4*r); eta=4*r*r/M.a; print(f'   rho={r}: lambda=1+{c*r:.5f} +- {4*r*math.sqrt(M.sig2*eta):.2e};  shift of centre by mixed groups {4*r*r*4/3:.2e};  groups needed ~10^{(M.logbudget(r,c,eta,.25)-math.log(eta))/math.log(10):.0f}')
