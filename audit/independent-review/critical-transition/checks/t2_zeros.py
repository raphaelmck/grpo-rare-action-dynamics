"""Where do K and its mixed-group part c*Ib vanish?"""
from theory import *
print('G=2, SD: K=(C-A)/(A(1-b))-1/b; zero at C/A=1/b. check:',Model(b=.5).K(),Model(b=.25,C=4.).K())
print('Project defaults b=.06807 A=2 C=3 G=8 eps=1e-4'); M=Model(G=8,A=2.,C=3.,b=.06807,eps=1e-4); print(' c*',M.cstar,'Ib',M.Ib(),'c*Ib',M.cstar*M.Ib(),'K',M.K())
print('Ib by group size and gap ratio (R_M-R_H)/(R_H-R_F), SD normalization, b=.25 then b=.068, b=.6')
for b in (.25,.06807,.6):
    print('b',b)
    for G in (2,3,4,8,16):
        print('  G',G,[f'{gr}:{Model(G=G,b=b,rew=(0,-1.,gr)).Ib():+.4f}' for gr in (.05,.176,.5,1,2,5)])
print('Raw centering',[f'{gr}:{Model(G=8,rew=(0,-1.,gr),normalize=False).Ib():+.4f}' for gr in (.05,.176,.5,1,2,5)])
print('gap ratio at which Ib=0 (SD):')
for G in (3,4,8,16):
    for b in (.06807,.25,.6):
        f=lambda lg:Model(G=G,b=b,rew=(0,-1.,math.exp(lg))).Ib()
        g=np.linspace(math.log(.001),math.log(200),60); v=[f(x) for x in g]
        print('  G',G,'b',b,[round(math.exp(brentq(f,g[i],g[i+1])),4) for i in range(59) if v[i]*v[i+1]<0], 'range of Ib',round(min(v),3),round(max(v),3))
