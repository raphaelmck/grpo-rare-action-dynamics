"""Frozen-head training and exact readouts from the live initial states."""
from functools import lru_cache
import numpy as np
from panels import choice, digits
from tasks import roles
from train import sample, gradient, advantage
from tree import softmax, refs, leaves, aggregate

TICKS = (0,1,10,25,50,100)
SEEDS = tuple(843001+10*j for j in range(30))
KINDS = ('ar','three')
FIELDS = ('MH','L','C','M_pp','F_pp','H_pp','MF','TV_pp')
SPECS = ('ar_lora','ar_head','three_lora','three_head','matched_head')
TEST = np.arange(64,116)

@lru_cache(None)
def labels(kind):
    if kind=='ar':
        return roles('sort', digits(), ['0123456789']*180)
    assert kind=='three'
    return np.argsort([x['roles'] for x in choice()],axis=1)

def schedule(seed,steps=100):
    return (np.random.default_rng(seed+1).integers(64,size=steps),
            np.random.default_rng(seed+2).random((steps,8,3)))

def probabilities(z):
    p=leaves(softmax(z),3 if z.shape[-1]==10 else 1)
    assert np.isfinite(p).all() and (p>0).all()
    np.testing.assert_allclose(p.sum(-1),1.,atol=2e-12,rtol=0.)
    return p

def readout(p0,p,r):
    """Last axis contains percentages or nats per prompt. Return per-leaf addends too."""
    h0,_,m0=aggregate(p0,r).T
    h,f,m=aggregate(p,r).T
    mask=r==2
    assert (mask.sum(-1)==(219 if p.shape[-1]==1000 else 1)).all()
    a=p0[mask].reshape(len(p),-1)
    b=p[mask].reshape(len(p),-1)
    w0=a/m0[:,None]
    w=b/m[:,None]
    fixed=w0*(np.log(b/a)-np.log(h/h0)[:,None])
    mix=w0*np.log(w0/w)
    L=fixed.sum(1)
    C=mix.sum(1)
    assert C.min()>-1e-12
    mh=np.log(m/h)
    np.testing.assert_allclose(mh-np.log(m0/h0),L+C,atol=1e-11,rtol=0)
    movement=50*np.abs(p-p0).sum(-1)
    return np.column_stack((mh,L,C,100*m,100*f,100*h,np.log(m/f),movement)),(w0,fixed,mix)

def matched_logits(ar0):
    a=aggregate(probabilities(ar0),labels('ar'))
    z=np.take_along_axis(np.log(a),labels('three'),1)[:,None,:]
    np.testing.assert_allclose(aggregate(probabilities(z),labels('three')),a,atol=1e-13)
    return z

def fit(x,z,r,seed,steps=100):
    """Two independent optimizers. The feature tensor is the one captured by engine.py."""
    length=3 if z.shape[-1]==10 else 1
    assert x.shape==z.shape[:-1]+(64,)
    np.testing.assert_allclose((x*x).mean(-1),1.,atol=1e-12,rtol=0)
    ref=refs(softmax(z[:64]),r[:64],length)
    bank=np.stack([ref[k] for k in 'AP'])
    order,u=schedule(seed,steps)
    w=np.zeros((2,64,z.shape[-1]))
    m=np.zeros_like(w)
    v=np.zeros_like(w)
    checkpoints={0:w.copy()}
    draws=[]
    for t,i in enumerate(order,1):
        ids=np.repeat(i,2)
        nodes,tokens,p,states,leaf=sample(x,z,w,ids,np.repeat(u[None,t-1,:,:length],2,0))
        q=bank[np.arange(2)[:,None,None],i,nodes,tokens]
        adv=advantage(np.where(r[i,leaf]==1,-1.7,0.))
        g,_=gradient(states,p,tokens,q,adv,np.full(2,.1))
        m=.9*m+.1*g
        v=.999*v+.001*g*g
        w+=.003*(m/(1-.9**t))/(np.sqrt(v/(1-.999**t))+1e-8)
        draws.append(leaf)
        if t in TICKS or t==steps:checkpoints[t]=w.copy()
    assert np.isfinite(w).all()
    np.testing.assert_equal(draws[0][0],draws[0][1])
    return checkpoints,np.asarray(draws)

def check_trace(path,seed,kind,z0,steps):
    """Independent stepwise CDF and selected fixed-reference replay."""
    r=labels(kind)
    order,u=schedule(seed,steps)
    T=3 if kind=='ar' else 1
    width=z0.shape[-1]
    p0=probabilities(z0[:64])
    b=(p0*(r[:64]==1)).sum(1,keepdims=True)
    first=[]
    for arm in 'AP':
        ref=p0 if arm=='A' else p0*np.where(r[:64]==1,.1,(1-.1*b)/(1-b))
        with np.load(path/(arm+'.npz')) as file:
            np.testing.assert_equal(file['order'],order)
            np.testing.assert_equal(file['u'],u[:,:,:T])
            assert np.isfinite(file['norm']).all()
            pre=file['pre']
            assert pre.shape==(steps,*z0.shape[1:])
            np.testing.assert_equal(pre[0],z0[order[0]])
            prob=softmax(pre)
            ix=np.zeros((steps,8),int)
            prefix=np.zeros_like(ix)
            for t in range(T):
                row=np.arange(steps)[:,None]
                p=prob[row,ix]
                token=(u[:,:,t,None]>=p.cumsum(-1)[...,:-1]).sum(-1)
                new=prefix*width+token
                child=ref.reshape(64,width**(t+1),-1).sum(-1)
                parent=child.reshape(64,-1,width).sum(-1)
                q=child[order[:,None],new]/parent[order[:,None],prefix]
                np.testing.assert_allclose(file['lq'][:,:,t],np.log(q),atol=1e-10,rtol=0.)
                lp=np.log(np.take_along_axis(p,token[:,:,None],-1)[:,:,0])
                np.testing.assert_allclose(file['lp'][:,:,t],lp,atol=1e-10,rtol=0.)
                ix=ix*width+1+token
                prefix=new
            np.testing.assert_equal(file['leaf'],prefix)
            first.append(prefix[0])
    np.testing.assert_equal(first[0],first[1])
    return first[0]

def contrast(v):
    # (..., procedure, reference, input, measure) -> (..., contrast, input, measure)
    d=v[...,0,:,:]-v[...,1,:,:]
    g=d[...,0,:,:]-d[...,1,:,:]
    l=d[...,2,:,:]-d[...,3,:,:]
    out=np.concatenate([d,np.stack([g,l,g-l,d[...,4,:,:]-d[...,1,:,:]],-3)],-3)
    np.testing.assert_allclose(out[...,0],out[...,1]+out[...,2],atol=2e-11,rtol=0)
    return out

CONTRASTS=SPECS+('ar_lora_minus_head','three_lora_minus_head','interaction','matched_minus_ar_head')
