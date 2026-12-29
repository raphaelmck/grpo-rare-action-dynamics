"""Exploratory sensitivity. Only projection changes. Keep streams, training and readouts fixed."""
import numpy as np
from pathlib import Path
import train,tree
from local_response import contrast,slope
_,xs,r,raw,h=tree.load(Path('private/cache/sort.npz'))
z=raw/3
n=64
ref=tree.refs(tree.softmax(z[:n]),r[:n],3)
bank=np.stack([ref['A'],ref['P']])
b=30
seeds=7363001+10*np.arange(b)
order=np.stack([np.random.default_rng(s+1).integers(n,size=100) for s in seeds])
u=np.stack([np.random.default_rng(s+2).random((100,8,3)) for s in seeds])
res=[]
with np.load('private/out.npz') as f:
    control=f['weights'].reshape(30,8,64,10)[:,:2].reshape(60,64,10)
for proj in range(591376,591382):
    x=h.astype(float) @ np.random.default_rng(proj).normal(size=(h.shape[-1],64))
    x/=np.sqrt(np.mean(x*x,-1,keepdims=True))
    grad=contrast(x[:n],bank[0],bank[1],.1,3).sum(0)
    local=slope(z[:n],x[:n]@grad,r[:n],3)[:,1]
    pool=slope(z[64:116],x[64:116]@grad.mean(0),r[64:116],3)[:,1]
    w=np.zeros((b*2,64,10));mom=np.zeros_like(w);sq=np.zeros_like(w)
    for t in range(100):
        ids=np.repeat(order[:,t],2)
        nodes,tokens,p,states,leaf=train.sample(x,z,w,ids,np.repeat(u[:,t],2,axis=0))
        q=bank[(np.arange(60)%2)[:,None,None],ids[:,None,None],nodes,tokens]
        label=r[ids[:,None],leaf]
        adv=train.advantage(np.where(label==1,-1.7,0.))
        g,_=train.gradient(states,p,tokens,q,adv,np.full(60,.1))
        mom=.9*mom+.1*g
        sq=.999*sq+.001*g*g
        w+=.003*(mom/(1-.9**(t+1)))/(np.sqrt(sq/(1-.999**(t+1)))+1e-8)
    if proj==591376: np.testing.assert_array_equal(w,control)
    v=train.metrics(w,x,z,r,np.zeros_like(r),3)
    diff=v[::2]-v[1::2]
    res.append(diff)
    on=np.array([row[np.unique(o),3].mean() for row,o in zip(diff,order)])
    test=diff[:,64:116].mean(axis=1)
    print(proj,'same initial',round(local.mean(),5),'positive',sum(local>0),'pool initial',round(pool.mean(),6),'visited MH',round(on.mean(),6),'test MH',round(test[:,3].mean(),6),'wins',sum(test[:,3]>0),'M pp',round(100*test[:,2].mean(),5))
np.save('private/projection.npy',np.array(res))
