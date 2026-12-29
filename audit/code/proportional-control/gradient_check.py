"""CPU-only verification at fixed policies, with no parameter updates or network."""
from pathlib import Path
import sys
import hashlib
import numpy as np
import torch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'reference-bonus'))
import checks as old

G,K = old.G,old.K
N,MULT = old.N,old.MULT


def refs(base):
    a,b,r = base
    d=.9*b
    c0=r/(a+r)
    A=base
    P=np.array([a*(1-.1*b)/(1-b),.1*b,r*(1-.1*b)/(1-b)])
    B=np.array([a+d,.1*b,r])
    np.testing.assert_allclose(P.sum(),1,atol=2e-15,rtol=0)
    np.testing.assert_allclose(P[2]/P[0],r/a,atol=1e-14)
    np.testing.assert_allclose(P-B,d*c0*np.array([-1,0,1]),atol=1e-15)
    return A,B,P


def components(z,c):
    return np.column_stack((z[:,1],z[:,2]+c*z[:,1]))


def analytic(n,base,p):
    a,b,r=base
    h,f,m=p
    i,j,k=n.T
    c=m/(m+h)
    c0=r/(a+r)
    v=K*.9*b/G
    u=v*((1-f)*j/f+f*((1-c0)*i/h+c0*k/m))
    y=v*(c*(1-c0)*i/h-(1-c)*c0*k/m)
    return np.column_stack((u,y))


def common(base,p,n,mult):
    A,B,P=refs(base)
    c0=base[2]/(base[0]+base[2])
    c=p[2]/(p[0]+p[2])
    b=base[1]
    d=.9*b
    prob=mult*np.prod(p**n,axis=1)
    np.testing.assert_allclose(prob.sum(),1,atol=1e-12)
    ka,kb,kp=[old.kl(n,p,q) for q in (A,B,P)]
    score=ka-kp
    xy=components(score,c)
    np.testing.assert_allclose(xy,analytic(n,base,p),atol=2e-14,rtol=1e-11)
    assert np.all(xy[:,0]>0)
    np.testing.assert_allclose(prob@score,K*d*np.array([c0-1,1,-c0]),atol=2e-14)
    np.testing.assert_allclose(prob@xy,K*d*np.array([1,c-c0]),atol=2e-14)
    np.testing.assert_allclose(prob@components(kp-kb,c),[0,K*d*c0],atol=2e-14)
    # Stronger mean matching with a changed per-prompt kappa.
    ratio=(1-b)/(1-.1*b)
    rescaled=components(ka-ratio*kp,c)
    np.testing.assert_allclose(prob@rescaled,[K*(1-ratio)*(1-p[1]),0],atol=2e-14)
    np.testing.assert_allclose(rescaled[:,1],K*(1-ratio)*(c*n[:,0]-(1-c)*n[:,2])/G,atol=2e-14)
    # Moving reference allocated by current conditional frequency, detached.
    moving=A+d*np.array([1-c,-1,c])
    np.testing.assert_allclose(prob@components(ka-old.kl(n,p,moving),c),[K*d,0],atol=2e-14)
    return prob,xy,score


class NoStep:
    def zero_grad(self,set_to_none):
        assert set_to_none
    def step(self):
        pass


def torch_refs(raw):
    a=raw.log_softmax(-1)
    b=a[...,1].exp()
    shift=torch.log1p(-.1*b)-torch.log1p(-b)
    return a,torch.stack((a[...,0]+shift,a[...,1]+np.log(.1),a[...,2]+shift),-1)


def production(base,p):
    raw=torch.tensor(np.log(base),dtype=torch.float32)
    ra,rp=torch_refs(raw)
    worst=0.
    for n in N:
        g=torch.tensor(np.repeat(np.arange(3),n))
        def evaluate(ref):
            scores=torch.tensor(np.log(p),dtype=torch.float32,requires_grad=True)
            data=old.mechanism.update(scores,ref,g,g,torch.tensor([0.,-1.7,0.]),K,
                                      'k3',NoStep(),True)
            return data,-scores.grad.detach().numpy().astype(float)
        (a,ga),(z,gp)=evaluate(ra),evaluate(rp)
        for key in ('reward_gradient','advantages'):
            np.testing.assert_array_equal(a[key],z[key])
        target=analytic(n[None],base,p)[0]
        c=p[2]/(p[2]+p[0])
        worst=max(worst,abs(components((ga-gp)[None],c)[0]-target).max())
    assert worst<2e-6
    return worst


def ordered(base,p):
    counts=old.COUNTS
    prob,xy,score=common(base,p,counts,1)
    g=torch.tensor(old.GROUPS)
    reward=torch.tensor([0.,-1.7,0.],dtype=torch.double)[g]
    adv=(reward-reward.mean(1,keepdim=True))/(reward.std(1,keepdim=True)+old.EPS)
    adv[reward.amax(1)==reward.amin(1)]=0
    z=torch.tensor(np.tile(np.log(p),(len(g),1)),requires_grad=True)
    def loss(q):
        lp=z.log_softmax(1).gather(1,g)
        diff=torch.tensor(np.log(q))[g]-lp
        return (-adv*lp+K*(diff.expm1()-diff)).mean(1).sum()
    A,_,P=refs(base)
    grad=-torch.autograd.grad(loss(A)-loss(P),z)[0].numpy()
    np.testing.assert_allclose(grad,score,atol=2e-13)
    return np.max(abs(grad-score))


def orthogonal_adam(base):
    # Independent parameters u and y. Analytical first step divided by LR.
    # No parameter, model or state is updated.
    reward=old.decompose(N,0.)[0]
    values=[]
    for q in base:
        A,B,P=refs(q)
        c=q[2]/(q[0]+q[2])
        prob=MULT*np.prod(q**N,axis=1)
        ra=components(reward,c)[:,1]
        rp=ra+components(old.kl(N,q,P),c)[:,1]
        np.testing.assert_allclose(prob@ra,0,atol=1e-14)
        np.testing.assert_allclose(prob@rp,0,atol=1e-14)
        def step(g):
            return g/(abs(g)+1e-8)
        delta=step(ra)-step(rp)
        values.append([prob@delta,prob[N[:,0]==G]@delta[N[:,0]==G]])
    print('orthogonal logit coordinates Adam first A-P conditional response / lr, all-H contribution',
          np.mean(values,axis=0))
    assert np.mean(values,axis=0)[0]>.5


def init_report(base):
    a,b,r=base.T
    c0=r/(1-b)
    d=.9*b
    scale=(1-.1*b)/(1-b)
    print("q_M A, P, absolute increment, mean relative increment, min/max relative",
          r.mean(),(r*scale).mean(),(d*c0).mean(),(scale-1).mean(),scale.min()-1,scale.max()-1)
    print("c0 min, mean, max",c0.min(),c0.mean(),c0.max())
    print("conditional log reference gap A-B and P-B",np.log1p(d/a).mean())
    print("conditional gain matching kappa min/mean/max", *(op(K/scale) for op in (np.min,np.mean,np.max)))
    stats=[]
    for q in base:
        prob,xy,score=common(q,q,N,MULT)
        # Exact category signs via count condition, independent of tiny FP residuals.
        i,j,k=N.T
        c=q[2]/(1-q[1])
        direct=K*.9*q[1]/(G*(1-q[1]))*(c*i-(1-c)*k)
        np.testing.assert_allclose(xy[:,1],direct,atol=2e-14)
        var=(K*.9*q[1])**2*c*(1-c)/(G*(1-q[1]))
        np.testing.assert_allclose(prob@(direct**2),var,atol=1e-15)
        assert np.isclose(prob@(direct*xy[:,0]),0,atol=1e-15)
        slope=score[:,2]-score[:,0]
        stats.append([prob@(direct>0),prob@(direct<0),prob@(direct==0),var,
                      prob@(slope<0),prob@slope,prob@abs(direct)])
    vals=np.mean(stats,0)
    print("initial positive/negative/tie pooled y coefficient",vals[:3])
    print("initial RMS, mean absolute pooled y coefficient",np.sqrt(vals[3]),vals[6])
    print("independent logits negative slope probability, mean A-P slope, A-B, ratio",
          vals[4],vals[5],K*d.mean(),vals[5]/(K*d.mean()))
    print("c/c0, pooled y A-P, A-B (means of local coefficients)")
    for fac in (.25,.5,1,2,4):
        print(fac,np.mean(K*d*(fac-1)*c0),np.mean(K*d*fac*c0))
    with np.load(old.SORT/'1644705/forward.npz') as f:
        la,lp=torch_refs(torch.tensor(f['train'],dtype=torch.float32)/2)
    err=abs((la[:,2]-la[:,0])-(lp[:,2]-lp[:,0])).max().item()
    assert err<2e-6 and torch.all(lp[:,2]>la[:,2])
    assert torch.equal(lp[:,1],old.anchor.log_reference(torch.tensor(frozen_raw(),dtype=torch.float32),.1)[:,1])
    target=np.stack([refs(q)[2] for q in base])
    np.testing.assert_allclose(lp.numpy(),np.log(target),rtol=0,atol=2e-6)
    print("FP32 maximum conditional log-odds mismatch vs A",err)


def frozen_raw():
    with np.load(old.SORT/'1644705/forward.npz') as f:
        return f['train']/2


def streams():
    # Keep original scientific index IDs. P indices form a disjoint appended range.
    out=hashlib.sha256()
    indices=[]
    for block in range(30):
        seed=2710001+10*block
        p,u=old.pilot.schedule(seed,600)
        for idx in [4*block+i for i in range(4)]+[120+block]:
            indices.append(idx)
            j=idx//4 if idx<120 else idx-120
            assert old.pilot.schedule(2710001+10*j,600)==(p,u)
        out.update(np.asarray(p,dtype="<i4").tobytes())
        out.update(np.asarray(u,dtype="<f8").tobytes())
    assert sorted(indices)==list(range(150))
    print("150 unique indices, 30 shared schedules, digest",out.hexdigest())


if __name__=="__main__":
    assert __debug__
    base=old.validate()
    streams()
    q=base[np.argmax(base[:,1])]
    states=[q,np.array([.994,.005,.001]),np.array([.775,.025,.20]),np.array([.20,.60,.20])]
    print("4 states, 6561 ordered groups each, max FP64 discrepancy",max(ordered(q,p) for p in states))
    print("4 states, 45 count types each, max FP32 discrepancy",max(production(q,p) for p in states))
    init_report(base)
    orthogonal_adam(base)
