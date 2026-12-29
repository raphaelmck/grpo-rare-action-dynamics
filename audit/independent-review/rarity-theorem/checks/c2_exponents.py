"""Mean-flow exponents: 3-action geometry sweep, several competitors, boundary cases."""
import numpy as np
from model import *
rew=[0,-1.7,.3]; tab=groups(rew); b=.06807
print('A. three actions, kappa=0, A=C=2. slope over the last two rarity octaves-of-ten')
rh=np.array([1e-3,1e-4,1e-5,1e-6])
for lam in (-.5,-.2,0,.2,1/3,.5,.6,.7):
    T=[hit([1-b-r,b,r],gram3(lam),tab,level=.1) for r in rh]
    print(f'lam={lam:6.3f} pred={1/(1-lam):6.3f} local slopes',np.round(slopes(rh,T),3))
print('B. C<B (violates the theorem hypothesis, still positive definite): A=2,B=1,C=.8 pred 2')
T=[hit([1-b-r,b,r],np.array([[2,1],[1,.8]]),tab) for r in rh]; print(np.round(slopes(rh,T),3))
print('C. lam>=1 with C large enough for positive definiteness; T (inf = not reached by 1e40)')
for lam,C in ((1.,3.),(1.2,4.)):
    r2=np.array([.03,.02,.01,.005,.0025]); T=np.array([hit([1-b-r,b,r],gram3(lam,2.,C),tab) for r in r2]); print(lam,T, ' rho*log T',np.round(r2*np.log(T),4))
print('D. tabular softmax with n negative-advantage competitors, unequal rewards; pred exponent n+1')
for n,rw in ((1,[0,-1.7,.3]),(2,[0,-1.7,-.6,.3]),(3,[0,-1.7,-.6,-1.1,.3])):
    tb=groups(rw,8); M=np.eye(n+1)+1; r2=np.array([1e-2,1e-3,1e-4,1e-5])
    T=[hit([1-b-r]+[b/n]*n+[r],M,tb,tmax=1e60) for r in r2]; print(n,rw,'slopes',np.round(slopes(r2,T),3))
print('E. general Gram, two competitors: lam_eff = m^T G^-1 1')
rng=np.random.default_rng(4)
for _ in range(4):
    while True:
        F=rng.normal(size=(3,3))+.8; S=F@F.T; w=np.linalg.solve(S[:2,:2],np.ones(2)); lam=S[:2,2]@w
        if w.min()>0.05 and -.5<lam<.7: break
    tb=groups([0,-1.7,-.6,.3]); r2=np.array([1e-4,1e-6,1e-8]); T=[hit([1-b-r,b/2,b/2,r],S,tb,tmax=1e60) for r in r2]
    print(f'lam_eff={lam:.3f} pred={1/(1-lam):.3f} slopes',np.round(slopes(r2,T),3))
print('F. no competitor (r_F=r_H): pred 1'); tb=groups([0,0,.3])
print(np.round(slopes(rh,[hit([1-b-r,b,r],gram3(.5),tb) for r in rh]),3))
print('G. intermediate competitor r_F=.15 between H and M'); tb=groups([0,.15,.3])
print(np.round(slopes(rh,[hit([1-b-r,b,r],gram3(.5),tb) for r in rh]),3))
print('H. natural-gradient flow, same rewards: T and T/log(1/rho)')
T=np.array([hit([1-b-r,b,r],None,tab,natural=True) for r in rh]); print(T,T/np.log(1/rh))
print('I. infinite group with SD normalization: pred 1/(2(1-lam)); raw advantages: 1/(1-lam)')
for lam in (1/3,.5,.6):
    T=[hit([1-b-r,b,r],gram3(lam),rew_pop=np.array(rew)) for r in rh]; Tr=[hit([1-b-r,b,r],gram3(lam),groups(rew,normalize=False)) for r in rh]
    print(f'lam={lam:.3f} pop-norm pred {1/(2*(1-lam)):.3f}',np.round(slopes(rh,T),3),' raw pred',round(1/(1-lam),3),np.round(slopes(rh,Tr),3))
print('J. perturbing the overlap at accessible rarity: T(lam)/T(.5)')
for r in (.02,.005,.00125):
    T0=hit([1-b-r,b,r],gram3(.5),tab); print(r,round(T0,2),{l:round(hit([1-b-r,b,r],gram3(l),tab)/T0,2) for l in (.4,.45,.55,.6)})
