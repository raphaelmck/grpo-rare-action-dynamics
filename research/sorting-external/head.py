import argparse
from pathlib import Path
import numpy as np
from panels import digits
from tree import load, softmax, refs, leaves, aggregate
from train import features, sample, gradient, advantage
from local_response import contrast, slope

def data(kind):
    if kind in ('ar','matched'):
        _,xs,r,z,h=load(Path('../sorting-transfer-check/private/cache/sort.npz'))
        assert list(xs)==digits()
        z/=3
        if kind=='ar':return features(h,64),z,r,64,116
        masses=aggregate(leaves(softmax(z),3),r)
    with np.load('private/'+('three' if kind=='matched' else kind)+'.npz') as f:
        x=features(f['h'],64)
        r=np.argsort(f['roles'],axis=1)
        raw=np.log(masses) if kind=='matched' else f['orig'].astype(float)/f['temp']
        z=np.take_along_axis(raw,r,1)
        if kind=='three':np.testing.assert_equal(z,f['raw'].astype(float)/3)
        return x[:,None],z[:,None],r,*((256,384) if kind=='five' else (64,116))

def split_inputs(inputs,seed):
    x,z,r,n,end=inputs
    if seed is None:return inputs
    assert n==64 and end==116
    ix=np.random.default_rng(seed).permutation(end)
    return x[ix],z[ix],r[ix],n,end

def run(a):
    x,z,r,n,end=split_inputs(data(a.kind),a.split)
    length=3 if a.kind=='ar' else 1
    ref=refs(softmax(z[:n]),r[:n],length)
    bank=np.stack([ref['A'],ref['P']])
    if a.center:
        x=x-x[:n].mean((0,1))
    grad=contrast(x[:n],*bank,.1,length).sum(0)
    local=slope(z[:n],x[:n]@grad,r[:n],length)
    mean=slope(z,x@grad.mean(0),r,length)
    print(a,'local, test slopes',local.mean(0),mean[n:end].mean(0))
    seeds=a.seed+10*np.arange(a.blocks)
    order=np.stack([np.random.default_rng(s+1).integers(n,size=a.steps) for s in seeds])
    u=np.stack([np.random.default_rng(s+2).random((a.steps,8,3)) for s in seeds])
    b=2*a.blocks
    w=np.zeros((b,64,z.shape[-1]))
    m=np.zeros_like(w)
    v=np.zeros_like(w)
    reads=[];ticks=[];draws=[];norms=[]
    for t in range(a.steps+1):
        if t in {0,1,10,25,50,100,120,300,600,a.steps}:
            ps=np.stack([aggregate(leaves(softmax(zz+xx@w),length),rr) for xx,zz,rr in zip(x,z,r)],1)
            np.testing.assert_allclose(ps.sum(-1),1.,atol=1e-12,rtol=0)
            reads.append(ps.reshape(a.blocks,2,len(x),3))
            ticks.append(t)
            p=ps[:,n:end]
            mh=np.log(p[...,2]/p[...,0]).mean(1)
            print(t,'HFM',p[::2].mean((0,1)),p[1::2].mean((0,1)),'MH',(mh[::2]-mh[1::2]).mean(),'wins',sum(mh[::2]>mh[1::2]))
        if t==a.steps:break
        ids=np.repeat(order[:,t],2)
        nodes,tokens,p,states,leaf=sample(x,z,w,ids,np.repeat(u[:,t,:,:length],2,axis=0))
        draws.append(leaf)
        q=bank[(np.arange(b)%2)[:,None,None],ids[:,None,None],nodes,tokens]
        label=r[ids[:,None],leaf]
        adv=advantage(np.where((label==1)&(a.mode!='flat'),-1.7,0.))
        g,_=gradient(states,p,tokens,q,adv,np.full(b,0. if a.mode=='zero' else .1))
        assert np.isfinite(g).all()
        m=.9*m+.1*g
        v=.999*v+.001*g*g
        if a.sgd:w+=a.lr*g
        else:w+=a.lr*(m/(1-.9**(t+1)))/(np.sqrt(v/(1-.999**(t+1)))+1e-8)
        norms.append(np.linalg.norm(w,axis=(1,2)))
    if a.mode=='flat':np.testing.assert_array_equal(w[::2],0.)
    if a.mode=='zero':np.testing.assert_array_equal(w[::2],w[1::2])
    np.testing.assert_array_equal(draws[0][::2],draws[0][1::2])
    with Path('private/'+a.name+'.npz').open('xb') as f:
        np.savez_compressed(f,reads=reads,draws=np.asarray(draws,dtype=np.int16),norms=norms,order=order,seeds=seeds,
            local=local,mean=mean,ticks=ticks,weights=w,n=n,end=end,config=str(a))

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('name')
    p.add_argument('kind',choices=['ar','three','five','matched'])
    p.add_argument('--split',type=int)
    p.add_argument('--seed',type=int,default=816001)
    p.add_argument('--steps',type=int,default=100)
    p.add_argument('--blocks',type=int,default=60)
    p.add_argument('--lr',type=float,default=.003)
    p.add_argument('--mode',choices=['neutral','flat','zero'],default='neutral')
    p.add_argument('--sgd',action='store_true')
    p.add_argument('--center',action='store_true')
    run(p.parse_args())
