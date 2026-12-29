"""Technical checks, including independent torch autograd and scalar path replay."""
import itertools
from pathlib import Path
import sys
import json
import numpy as np
import torch
from tasks import role, weak, oracle, strings
from train import sample, features, advantage, gradient, PAY, metrics
from tree import load, softmax, leaves, refs

torch.set_num_threads(1)


def labels():
    for task, wrong, miss in (("sort","501","115"),("reverse","500","501"),
                               ("copy","503","571")):
        x = "501"
        assert role(task,x,oracle(task,x))==0
        assert role(task,x,wrong)==1
        assert role(task,x,miss)==2
        assert not any(weak(task,x,v) for v in ("","51","50.", "5010", "５０１"))
    for s in itertools.product((0,2),repeat=8):
        assert not advantage(np.array(PAY["0"])[np.array([s])]).any()
    print("Three truth tables and 256 neutral accepted-only groups passed")


def gradients():
    rng = np.random.default_rng(1287)
    x = rng.normal(size=(2,111,11))
    z = rng.normal(size=(2,111,10))
    w = rng.normal(size=(2,11,10))*.1
    ids = np.array([1,0])
    uniforms = rng.random((2,8,3))
    nodes,tokens,p,states,leaf = sample(x,z,w,ids,uniforms)
    q = softmax(rng.normal(size=p.shape))
    ref = np.take_along_axis(q,tokens[...,None],-1)[...,0]
    pay = np.array([[0,-1.7,.3,0,0,.3,0,0],[0]*8])
    k = np.array([.1,.1])
    g,_ = gradient(states,p,tokens,ref,advantage(pay),k)
    W = torch.tensor(w,requires_grad=True)
    s = torch.tensor(states)
    logits = torch.tensor(z[ids[:,None,None],nodes])+torch.einsum("bgtd,bdv->bgtv",s,W)
    lp = logits.log_softmax(-1).gather(-1,torch.tensor(tokens[...,None])).squeeze(-1)
    ratio = (lp-lp.detach()).exp()
    r = torch.tensor(pay)
    a = ((r-r.mean(1,keepdim=True))/(r.std(1,keepdim=True)+.0001)).unsqueeze(-1)
    diff = torch.tensor(ref).log()-lp
    obj = torch.minimum(ratio*a,ratio.clamp(.8,1.2)*a)-.1*(diff.exp()-diff-1)
    obj.mean((1,2)).sum().backward()
    np.testing.assert_allclose(g,W.grad.numpy(),atol=2e-15,rtol=0.)
    print("Autograd max gradient error",np.abs(g-W.grad.numpy()).max())


def replay(path):
    d = np.load(path)
    config = json.loads(str(d["config"]))
    task,xs,r,raw,h = load(config["data"])
    z = raw/config["temp"]
    X = features(h,config["rank"])
    n = config["ntrain"]
    length=len(xs[0])
    base = softmax(z)
    p0=leaves(base,length)
    # Independent reference, direct leaf weights and prefix marginal ratios.
    targets={}
    for i in range(n):
        pi=p0[i]
        f=pi[r[i]==1].sum()
        for code in "APB":
            target=pi.copy()
            if code!="A":
                target[r[i]==1]*=.1
                if code=="B":
                    target[r[i]==0]+=.9*f
                else:
                    target[r[i]!=1]*=(1-.1*f)/pi[r[i]!=1].sum()
            targets[i,code]=target
    draws = d["draws"]
    lq=d["logref"].reshape(*draws.shape,length)
    lp=d["logp"].reshape(*draws.shape,length)
    for b,seed in enumerate(d["seeds"]):
        u=np.random.default_rng(seed+2).random((len(draws),8,length))
        ids=np.random.default_rng(seed+1).integers(n,size=len(draws))
        np.testing.assert_equal(ids,d["order"][b])
        for c,code in enumerate(d["cells"]):
            # Reconstruct each chosen q from sums over the literal digit prefix.
            for t,i in enumerate(ids):
                pi=targets[i,code[0]]
                for j,y in enumerate(draws[t,b,c]):
                    low,span=0,len(pi)
                    for k,ch in enumerate(str(y).zfill(length)):
                        denom=pi[low:low+span].sum()
                        span//=10
                        low+=int(ch)*span
                        v=pi[low:low+span].sum()/denom
                        assert abs(np.log(v)-lq[t,b,c,j,k]) < 4e-6
                        if t==0:
                            node=(10**k-1)//9+int(str(y).zfill(length)[:k] or 0)
                            probs=base[i,node]
                            assert np.searchsorted(probs.cumsum(),u[t,j,k])==int(ch)
                            assert abs(np.log(probs[int(ch)])-lp[t,b,c,j,k]) < 4e-6
    # Scalar paths and verifier computed independently of tree reduction.
    readings=d["reads"][-1]
    err=[]
    for j,w in enumerate(d["weights"]):
        b,c=divmod(j,len(d["cells"]))
        for i in range(n,len(xs)):
            q=softmax(z[i]+X[i]@w)
            pr=np.zeros(3)
            for s in strings("0123456789",length):
                mass=1.
                for k,ch in enumerate(s):
                    mass*=q[(10**k-1)//9+int(s[:k] or 0),int(ch)]
                if task=="sort":
                    good="".join(sorted(s))==s
                    correct=good and sorted(s)==sorted(xs[i])
                elif task=="copy":
                    good=(s[0],s[-1])==(xs[i][0],xs[i][-1])
                    correct=s==xs[i]
                else:
                    good=all(s.count(ch)==1 for ch in xs[i])
                    correct=s[::-1]==xs[i]
                pr[0 if correct else (2 if good else 1)]+=mass
            err.append(abs(pr-readings[b,c,i-n,:3]).max())
    assert max(err)<1e-12
    print(path,draws.size,"sequences, refs, startup draws, scalar endpoint max error",max(err))


if __name__=="__main__":
    labels()
    gradients()
    for path in sys.argv[1:]:
        replay(path)
