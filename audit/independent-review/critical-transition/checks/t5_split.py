"""Post hoc. Which part of the finite-rarity error at the project's constants comes from mixed groups?"""
import sys; sys.path.insert(0,'../benchmark')
from theory import *; import law
M=Model(G=8,A=2.,C=3.,b=.06807,eps=1e-4); mix=M.cstar*M.Ib(); print('K',round(M.K(),3),'mixed-group part',round(mix,3),'part already in the two-color race',round(M.K()-mix,3))
obs={(4,.01):.8777,(4,.0025):.9082,(7.35,.01):.2651,(7.35,.0025):.3771,(12,.01):.0138,(12,.0025):.0554}
print('c rho | observed | limit law | race with actual d (no mixed groups) | race + mixed-group center')
for (c,r),o in obs.items():
    s0,th=law.params(1.); s1,t1=law.params(1.,lam=1+c*r); cut=1/c; full=cut*(1+ r*c*M.Ib())
    print(c,r,'|',o,'|',*(f'{1-law.sf(a,b,t)[0]:.4f} |' for a,b,t in ((cut,s0,th),(cut,s1,t1),(full,s1,t1))))
