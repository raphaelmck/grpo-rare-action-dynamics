from model import *
from reduce import B
for rho,b,C,eta in [(.03,.3,5,.016),(.025,.25,6,.018),(.02,.2,4,.02),(.04,.3,5,.03),(.005,.06807,4,.006)]:
 lam=1+(C-1)*rho/(b+rho)
 print(rho,b,C,eta,lam)
 for l in [lam-.12,lam-.06,lam,lam+.06,lam+.12]:
    p=inner(rho,b,1,l,C,eta,B)
    print(round(l,4),*[f"{x:.2f},{y:.2f}" for x,y in zip(*p[:,3:])])
for G in [2,8]:
 for rho,b,C,eta,l in [(.005,.06807,1,.006,.5),(.02,.15,1,.006,.5),(.03,.2,2,.012,.7),(.03,.2,2,.024,.7),(.02,.15,4,.012,.9),(.02,.15,4,.006,1.1),(.03,.3,5,.016,1.363636),(.03,.25,4,.015,.9),(.04,.25,4,.012,.5)]:
    f=[local(rho,b,1,l,C,eta,1.7,.3,G,int(G==8),arm,B) for arm in [0,1]]
    print(G,rho,b,C,eta,l,'t',*(round(z[0],1) for z in f),'gaps',*(round(z,2) for z in f[0][-1]-f[1][-1]))
