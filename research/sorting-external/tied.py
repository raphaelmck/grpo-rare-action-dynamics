"""Diagnostic oracle head. All M leaves have one common unnormalized log change."""
import numpy as np
from tree import softmax,leaves,condition,refs,aggregate
from head import data,split_inputs
from train import advantage
import argparse

def tie(p,base,w,arithmetic=False):
    y=leaves(p,3)
    d=(np.log(y/base)*w).sum(-1,keepdims=True)
    a=np.where(w>0,base*np.exp(d),y)
    if arithmetic:
        a=np.where(w>0,w*np.where(w>0,y,0).sum(-1,keepdims=True),y)
    a=a/a.sum(-1,keepdims=True)
    return condition(a,10)

def backward(p,q,w,k,arithmetic=False):
    # k = ascent coefficients on log probabilities at the transformed nodes.
    # Traverse toward leaves through log(child mass) - log(parent mass).
    g=np.zeros((len(p),1))
    for ix in [slice(1),slice(1,11),slice(11,None)]:
        u=k[:,ix]
        g=(u+(g[...,None]-u.sum(-1,keepdims=True))*q[:,ix]).reshape(len(p),-1)
    np.testing.assert_allclose(g.sum(1),0,atol=1e-12)
    if arithmetic:
        raw=np.where(w>0,leaves(p,3),0)
        w=raw/raw.sum(-1,keepdims=True)
    g=np.where(w>0,w*np.where(w>0,g,0).sum(1,keepdims=True),g)
    # Back through the raw log path probabilities to each logit.
    dz=np.empty_like(p)
    for ix in [slice(11,None),slice(1,11),slice(1)]:
        u=g.reshape(len(p),-1,10)
        g=u.sum(-1)
        dz[:,ix]=u-p[:,ix]*g[...,None]
    return dz

def check(arithmetic):
    import torch
    torch.set_num_threads(1)
    rng=np.random.default_rng(815310)
    z=rng.normal(size=(4,111,10))
    base=leaves(softmax(rng.normal(size=z.shape)),3)
    w=base*(rng.random(base.shape)<.219)
    w/=w.sum(-1,keepdims=True)
    k=rng.normal(size=z.shape)
    p=softmax(z)
    q=tie(p,base,w,arithmetic)
    g=backward(p,q,w,k,arithmetic)
    t=torch.tensor(z,requires_grad=True)
    l=t.log_softmax(2)
    raw=(l[:,0,:,None,None]+l[:,1:11,:,None]+l[:,11:].reshape(-1,10,10,10)).flatten(1)
    b=torch.tensor(base).log()
    wt=torch.tensor(w)
    lifted=torch.where(wt>0,b+((raw-b)*wt).sum(1,keepdim=True),raw)
    if arithmetic:
        shift=raw.masked_fill(wt==0,-torch.inf).logsumexp(1,keepdim=True)
        lifted=torch.where(wt>0,wt.log()+shift,raw)
    leaf=lifted.softmax(1).reshape(-1,10,10,10)
    ab=leaf.sum(3)
    a=ab.sum(2)
    target=torch.cat([a[:,None],ab/a[:,:,None],(leaf/ab[:,:,:,None]).reshape(-1,100,10)],1)
    (target.log()*torch.tensor(k)).sum().backward()
    np.testing.assert_allclose(target.detach().numpy(),q,atol=1e-13)
    np.testing.assert_allclose(t.grad.numpy(),g,atol=1e-12)
    print('independent Torch error',abs(t.grad.numpy()-g).max())

def run(a):
    x,z,r,n,end=split_inputs(data('ar'),a.split)
    base=leaves(softmax(z),3)
    w=base*(r==2)
    w/=w.sum(1,keepdims=True)
    init=tie(softmax(z),base,w,a.arithmetic)
    np.testing.assert_allclose(init,softmax(z),atol=2e-15,rtol=1e-13)
    ref=refs(init[:n],r[:n],3)
    bank=np.stack([ref['A'],ref['P']])
    seeds=a.seed+10*np.arange(a.blocks)
    b=2*a.blocks
    order=np.stack([np.random.default_rng(s+1).integers(n,size=100) for s in seeds])
    u=np.stack([np.random.default_rng(s+2).random((100,8,3)) for s in seeds])
    theta=np.zeros((b,64,10))
    m=np.zeros_like(theta); v=np.zeros_like(theta)
    row=np.arange(b)[:,None]
    draws=[];reads=[];ticks=[]
    for t in range(101):
        if t in (0,1,10,25,50,100):
            vals=[]
            for j in range(len(x)):
                seq=leaves(tie(softmax(z[j]+x[j]@theta),base[j],w[j],a.arithmetic),3)
                hfm=aggregate(seq,r[j])
                np.testing.assert_allclose(seq[:,r[j]==2]/hfm[:,2,None],np.broadcast_to(w[j,r[j]==2],(b,219)),atol=1e-13)
                vals.append(hfm)
            panel=np.stack(vals,1)
            reads.append(panel.reshape(-1,2,len(x),3));ticks.append(t)
            p=panel[:,n:end]
            mh=np.log(p[...,2]/p[...,0]).mean(1)
            print(t,'HFM',p[::2].mean((0,1)),p[1::2].mean((0,1)),'MH',(mh[::2]-mh[1::2]).mean(),'wins',sum(mh[::2]>mh[1::2]))
        if t==100:break
        ids=np.repeat(order[:,t],2)
        p=softmax(z[ids]+x[ids]@theta)
        q=tie(p,base[ids],w[ids],a.arithmetic)
        node=np.zeros((b,8),int)
        path=[]
        for us in np.repeat(u[:,t],2,axis=0).transpose(2,0,1):
            token=(us[...,None]>=q[row,node].cumsum(-1)[...,:-1]).sum(-1)
            path.append((node,token))
            node=1+node*10+token
        leaf=node-111
        draws.append(leaf)
        label=r[ids[:,None],leaf]
        adv=advantage(np.where((label==1)&(not a.flat),-1.7,0.))
        k=np.zeros_like(q)
        for node,token in path:
            ratio=bank[row%2,ids[:,None],node,token]/q[row,node,token]
            np.add.at(k,(row,node,token),(adv+.1*(ratio-1))/24)
        g=x[ids].transpose(0,2,1)@backward(p,q,w[ids],k,a.arithmetic)
        m=.9*m+.1*g
        v=.999*v+.001*g*g
        theta+=.003*(m/(1-.9**(t+1)))/(np.sqrt(v/(1-.999**(t+1)))+1e-8)
    if a.flat:np.testing.assert_array_equal(theta[::2],0.)
    with open('private/'+a.name+'.npz','xb') as f:
        np.savez_compressed(f,reads=reads,draws=np.asarray(draws,dtype=np.int16),order=order,seeds=seeds,ticks=ticks,weights=theta)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('name')
    p.add_argument('--arithmetic',action='store_true')
    p.add_argument('--split',type=int)
    p.add_argument('--seed',type=int,required=True)
    p.add_argument('--blocks',type=int,default=60)
    p.add_argument('--flat',action='store_true')
    p.add_argument('--check',action='store_true')
    a=p.parse_args()
    if a.check:check(a.arithmetic)
    run(a)
