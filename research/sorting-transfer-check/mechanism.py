"""Exploratory follow-up after the 100-update result. Same split, fixed rewards and optimizer.
Modes: sampled k3, exact action expectation at visited prefixes, and exact prefix+action
expectation for sampled prompt. Expectation is conditional on the arm's current policy."""
import numpy as np
from pathlib import Path
import train,tree
_,xs,r,raw,h=tree.load(Path('private/cache/sort.npz'))
x=train.features(h,64)
z=raw/3
n=64
ref=tree.refs(tree.softmax(z[:n]),r[:n],3)
bank=np.stack([ref['A'],ref['P']])
allcells=['sample_0','action_0','prefix_0','sample_flat','action_flat','prefix_flat']
k=len(allcells)*2
count=30*k
idx=np.arange(count)
which=idx%2
mode=(idx//2)%3
nflat=(idx//6)%2
w=np.zeros((count,64,10))
mom=np.zeros_like(w); sq=np.zeros_like(w)
seeds=7363001+10*np.arange(30)
order=np.stack([np.random.default_rng(s+1).integers(n,size=100) for s in seeds])
u=np.stack([np.random.default_rng(s+2).random((100,8,3)) for s in seeds])
sums=[]
for t in range(100):
    ids=np.repeat(order[:,t],k)
    nodes,tokens,p,states,leaf=train.sample(x,z,w,ids,np.repeat(u[:,t],k,axis=0))
    q=bank[which[:,None,None],ids[:,None,None],nodes]
    qchosen=np.take_along_axis(q,tokens[...,None],axis=-1)[...,0]
    label=r[ids[:,None],leaf]
    adv=train.advantage(np.where((label==1)&(nflat[:,None]==0),-1.7,0.))
    g,_=train.gradient(states,p,tokens,qchosen,adv,np.full(count,.1))
    reward,_=train.gradient(states,p,tokens,qchosen,adv,np.zeros(count))
    m=mode==1
    g[m]=reward[m]+.1*np.einsum('bgtd,bgtv->bdv',states[m],q[m]-p[m])/24
    m=mode==2
    xi=x[ids[m]]
    current=tree.softmax(z[ids[m]]+xi@w[m])
    target=bank[which[m],ids[m]]
    reach=np.concatenate([np.ones((len(xi),1)),current[:,0],(current[:,0,:,None]*current[:,1:11]).reshape(len(xi),100)],axis=1)
    np.testing.assert_allclose(reach.sum(1),3,atol=1e-14)
    g[m]=reward[m]+.1*xi.transpose(0,2,1)@((target-current)*reach[...,None])/3
    mom=.9*mom+.1*g
    sq=.999*sq+.001*g*g
    w+=.003*(mom/(1-.9**(t+1)))/(np.sqrt(sq/(1-.999**(t+1)))+1e-8)
    if t+1 in [1,25,100]:
        v=train.metrics(w,x[64:116],z[64:116],r[64:116],np.zeros_like(r[64:116]),3)
        v=v.reshape(30,k,52,-1)
        sums.append(v)
        delta=(v[:,::2]-v[:,1::2]).mean(2)
        ix=np.random.default_rng(7363456).integers(30,size=(20000,30))
        for j,name in enumerate(allcells):
            values=delta[:,j,3]
            print(t+1,name,'MH',round(values.mean(),6),'CI',np.quantile(values[ix].mean(1),[.025,.975]).round(6),'wins',sum(values>0),'M pp',round(100*delta[:,j,2].mean(),6))
with np.load('private/out.npz') as res:
    for m,j in [(0,0),(1,1),(6,4),(7,5)]:
        np.testing.assert_allclose(w[m::k],res['weights'][j::8],rtol=0,atol=1e-12)
print('Sampled controls reproduced at tolerance 1e-12')
for l,r1 in [(0,1),(1,2),(0,2),(3,5)]:
    change=delta[:,r1,3]-delta[:,l,3]
    print(allcells[r1],'-',allcells[l],round(change.mean(),6),np.quantile(change[ix].mean(1),[.025,.975]).round(6))
np.savez_compressed('private/diagnostic.npz',sums=sums,names=allcells)
