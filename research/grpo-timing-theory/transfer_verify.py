"""Independent scalar checks and retrospective stress test on the five other recorded projections."""
import numpy as np
from transfer_check import (archive, tree, train, p, x, r, h, z, L, D, test, f0, mu,
                            bank, gap, split, quadratic, flow)
from transfer_paths import run
from transfer_control import exact
from local_response import slope

# Verify derivatives using the original pipeline and its finite differences.
d = D.sum(0)
local = slope(z[:64],x[:64]@d,r[:64],3)[:,1]
np.testing.assert_allclose(local,(d*L[:64]).sum((1,2)),atol=1e-12)
print('positive on train',sum(local>0))
with np.load(archive/'out.npz') as res:
    w = res['weights'].reshape(30,8,64,10)[:,:2].reshape(-1,64,10)
small = w[:6]
tot = split(small,test)
q = quadratic(small,test)
eps = .0002
hess = (split(eps*small,test)[:,0]+split(-eps*small,test)[:,0])/(2*eps**2)
np.testing.assert_allclose(hess,q[:,:2].sum(1),atol=2e-7,rtol=0.)
print('quadratic FD max abs',np.max(abs(hess-q[:,:2].sum(1))))

def groups(f,i):
    a = (f*(r[i]==2)).reshape(-1,10,100).sum(2)
    return a/(f*(r[i]==0)).sum(-1,keepdims=True)
check = []
for i in range(64,116):
    f = tree.leaves(tree.softmax(z[i]+x[i]@small),3)
    weights = mu[i].reshape(10,100).sum(1)
    pos = weights>0
    check.append(np.log(groups(f,i)[:,pos]/groups(f0[i],i)[:,pos])@weights[pos])
np.testing.assert_allclose(np.mean(check,0),tot[:,0]-q[:,2],atol=1e-12)
print('first digit check OK')

# Differentiate a fixed-weight scalar surrogate at two nonzero heads.
# Keep prefix visitation and the group-weight distribution detached.
from math import comb
for arm in range(2):
    a = small[arm]
    prob = tree.softmax(z[:64]+x[:64]@a)
    masses = tree.leaves(prob,3)
    reach = flow(masses).sum(2,keepdims=True)
    b = (masses*(r[:64]==1)).sum(1)
    weight = 0.
    for j in range(1,8):
        v = j*(8-j)
        weight += comb(8,j)*b**j*(1-b)**(8-j)*v/(64*(np.sqrt(v/56)+1e-4/1.7))
    def surrogate(a):
        pi = tree.softmax(z[:64]+x[:64]@a)
        f = (tree.leaves(pi,3)*(r[:64]==1)).sum(1)
        return (.1*(bank[arm]*reach*np.log(pi)).sum((1,2))-weight*np.log(f/(1-f))).mean()/3
    grad = exact(small[:2])[arm]
    direction = grad/np.linalg.norm(grad)
    fd = (surrogate(a+1e-6*direction)-surrogate(a-1e-6*direction))/2e-6
    np.testing.assert_allclose(fd,np.linalg.norm(grad),atol=1e-9,rtol=0)
    print('full gradient FD abs',arm,abs(fd-np.linalg.norm(grad)))

# Use the prior recorded differences as an independent replay check.
def readout(xp,heads):
    pooled = []
    for i in range(64,116):
        f = tree.leaves(tree.softmax(z[i]+xp[i]@heads),3)
        delta = np.log(f/f0[i])
        change = np.log(groups(f,i).sum(1)/groups(f0[i],i).sum())
        fixed = delta@mu[i]-(delta*(r[i]==0)).sum(1)
        pooled.append(np.stack([change,fixed,change-fixed],1))
    return np.stack(pooled,1)

prior = np.load(archive/'projection.npy')
print('projection: total, fixed-leaf, mix | shared | residual')
for j in range(6):
    xp = h.astype(float)@np.random.default_rng(591376+j).normal(size=(h.shape[-1],64))
    xp /= np.sqrt((xp*xp).mean(2,keepdims=True))
    heads = run(7363001+10*np.arange(30),features=xp)
    shared = xp[:64,0].mean(0)
    shared /= np.linalg.norm(shared)
    part = shared[:,None]*(shared@heads)[:,None,:]
    rows = [gap(readout(xp,a)) for a in [heads,part,heads-part]]
    np.testing.assert_allclose(rows[0][:,:,0],prior[j,:,64:116,3],atol=1e-11,rtol=0)
    print(591376+j,*[row.mean((0,1)).round(6) for row in rows])
