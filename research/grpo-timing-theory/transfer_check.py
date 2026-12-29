"""Read-only CPU checks on the sorting archive. Run with the project's NumPy."""
from pathlib import Path
import sys
import numpy as np
root = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(root/'generative-grpo'))
import tree, train
from local_response import contrast

archive = root/'sorting-transfer-check'/'private'
_,xs,r,raw,h = tree.load(archive/'cache/sort.npz')
z = raw/3
x = train.features(h,64)
p = tree.softmax(z)
ref = tree.refs(p[:64],r[:64],3)
bank = np.stack([ref['A'],ref['P']])
D = contrast(x[:64],*bank,.1,3)
trainset = slice(64)
test = slice(64,116)
depth = [slice(1),slice(1,11),slice(11,111)]

def flow(a):
    t = a.reshape(-1,10,10,10)
    return np.concatenate([t.sum((2,3))[:,None,:],t.sum(3),t.reshape(-1,100,10)],axis=1)

def condition(a,labels,c):
    u = a*(labels==c)
    return u/u.sum(-1,keepdims=True)

f0 = tree.leaves(p,3)
mu = condition(f0,r,2)
h0 = condition(f0,r,0)
cross = flow(mu-h0)
score = cross-cross.sum(2,keepdims=True)*p
L = x.transpose(0,2,1)@score
def split(w,panel):
    """For each head, average over the panel. Return total, linear, normalizer, mixture, M (pp)."""
    vals = []
    for i in np.arange(len(x))[panel]:
        a = x[i]@w
        cur = tree.softmax(z[i]+a)
        f = tree.leaves(cur,3)
        logratio = np.log(f/f0[i])
        m = (f*(r[i]==2)).sum(1)
        m0 = f0[i,r[i]==2].sum()
        change = np.log(m/m0) - (logratio*h0[i]).sum(1)
        lin = (w*L[i]).sum((1,2))
        kl = (p[i]*np.log(p[i]/cur)).sum(2)
        norm = -kl@cross[i].sum(1)
        mix = np.log(m/m0) - (logratio*mu[i]).sum(1)
        np.testing.assert_allclose(change,lin+norm+mix,atol=2e-12,rtol=0)
        vals.append(np.stack([change,lin,norm,mix,100*(m-m0)],1))
    return np.mean(vals,axis=0)

def gap(v):
    return v[::2]-v[1::2]

def show(name,v):
    a = gap(v)
    print(name,'A-P',a.mean(0).round(6),'SE',(a.std(0,ddof=1)/np.sqrt(len(a))).round(6))

def quadratic(w,panel):
    """Quadratic coefficients for the three partition terms, plus KL chain contributions by depth."""
    vals = []
    for i in np.arange(len(x))[panel]:
        a = x[i]@w
        sc = a-(a*p[i]).sum(2,keepdims=True)
        v = (sc**2*p[i]).sum(2)
        qn = -.5*v@cross[i].sum(1)
        path = (sc[:,0,:,None,None]+sc[:,1:11,:,None]+sc[:,11:].reshape(-1,10,10,10)).reshape(-1,1000)
        qm = .5*((path**2)@mu[i]-(path@mu[i])**2)
        f = tree.leaves(tree.softmax(z[i]+a),3)
        mass = f*(r[i]==2)
        mf = flow(mass/mass.sum(1,keepdims=True))
        base = flow(mu[i])
        with np.errstate(divide='ignore',invalid='ignore'):
            log = np.log(base/mf)-np.log(base.sum(2,keepdims=True)/mf.sum(2,keepdims=True))
            terms = np.where(base>0,base*log,0)
        vals.append(np.stack([qn,qm,*[terms[:,s].sum((1,2)) for s in depth]],1))
    return np.mean(vals,axis=0)

if __name__ == '__main__':
    with np.load(archive/'out.npz') as res:
        w = res['weights'].reshape(30,8,64,10)
    print('total, linear, normalizer, mixture, Mpp. Archive cells 0 neutral and 4 flat')
    for j in [0,4]:
        for panel in [test,trainset]:
            v = split(w[:,j:j+2].reshape(-1,64,10),panel)
            print(j,panel,v[::2].mean(0).round(5),v[1::2].mean(0).round(5))
            show('endpoint',v)
    print('source depths 1,2,3 then total. Self, off-diagonal train, test')
    for d in [*D,D.sum(0)]:
        k = L.reshape(len(L),-1)@d.reshape(64,-1).T
        print(np.diag(k).mean(),k[:64][~np.eye(64,dtype=bool)].mean(),k[test].mean())

