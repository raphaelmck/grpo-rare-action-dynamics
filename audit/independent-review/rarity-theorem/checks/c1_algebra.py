"""Sampled gradient, 45-count reduction, Gram reduction, cumulative identity."""
import itertools,numpy as np
from model import *
rew=np.array([0.,-1.7,.3]); G=8; tab=groups(rew); N,W,R=tab
rng=np.random.default_rng(1); worst=0
seqs=np.array(list(itertools.product(range(3),repeat=8)))
onehot=np.eye(3)[seqs]                         # 6561 x 8 x 3
rr=rew[seqs]; A=(rr-rr.mean(1,keepdims=True)); sd=A.std(1,ddof=1); A=A/(sd[:,None]+1e-4); A[sd==0]=0
for _ in range(20):
    p=rng.dirichlet([.5]*3); k=rng.random(); q=rng.dirichlet([1]*3)
    pr=p[seqs].prod(1)
    # full score e_a - p with sampled k3 advantage q/p - 1 (not centred)
    coef=A+k*(q/p-1)[seqs]
    g=np.einsum('s,sj,sji->i',pr,coef,onehot-p)/8
    worst=max(worst,abs(g-drift(p,tab,k,q)).max())
print('brute-force 3^8 vs count drift, max abs error',worst)
# Gram reduction: explicit random 3-row feature matrix in R^5, one sampled update in parameter space
err=0
for _ in range(200):
    Phi=rng.normal(size=(3,5)); th=rng.normal(size=5); p=np.exp(Phi@th); p/=p.sum()
    a=rng.choice(3,8,p=p); r=rew[a]; B=r-r.mean(); s=B.std(ddof=1); B=B/(s+1e-4) if s else B*0
    grad=sum(B[j]*(Phi[a[j]]-p@Phi) for j in range(8))/8
    n=np.bincount(a,minlength=3); g=np.array([B[a==i].sum() for i in range(3)])/8
    U=Phi[1:]-Phi[0]; err=max(err,abs(U@grad-(U@U.T)@g[1:]).max())
print('Gram reduction, max abs error',err)
# cumulative identity log m = log rho + lam log(f/b)+(1-lam)log(h/a)+D V along a noisy path
Gm=gram3(.55,2.,2.7); lam=.55; D=2.7-1.1**2/2; p0=np.array([.9,.08,.02]); y=np.log(p0[1:]/p0[0]); V=0; e=0
for _ in range(20000):
    p=probs(y); n=rng.multinomial(8,p); c=np.where((N==n).all(1))[0][0]
    g=R[c]+.05*(n*(p0/p-1)/8-p*(n*(p0/p-1)/8).sum()); g=.05*g; y=y+Gm@g[1:]; V+=g[2]; p=probs(y)
    e=max(e,abs(np.log(p[2])-(np.log(.02)+lam*np.log(p[1]/.08)+(1-lam)*np.log(p[0]/.9)+D*V)))
print('identity along sampled path, max abs error',e,' final p',p)
# corner coefficients
f=1e-9; p=np.array([1-f,f,0]); print('alpha0',-drift(p,tab)[1]/f,' beta0',drift(np.array([1-f,0,f]),tab)[2]/f)
