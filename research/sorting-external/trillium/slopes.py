"""Post hoc CPU diagnostic. Expected raw A-P gradient at the common start.
All 30 initializations give identical forward policies at zero up factor.
Stack independent down factors vertically, up factors horizontally. At zero
each up-factor gradient slice is its own model's gradient. No optimizer step.
"""
import csv, hashlib, sys, time
from types import SimpleNamespace
from pathlib import Path
import numpy as np
import torch
from engine import Adapter, setup
from paired import SEEDS, probabilities
from tree import softmax, refs, aggregate

def stamp(ps):
    h=hashlib.sha256()
    for p in ps:h.update(p.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()

def dot(x,y):
    # Lists of up-factor gradients, each [out, seed * 8]
    return np.sum([torch.einsum('iks,iks->k',a.double().view(len(a),-1,8),
        b.double().view(len(b),-1,8)).numpy() for a,b in zip(x,y)],0)

def source(z,r,length):
    p=softmax(z.detach().numpy()[None])
    q=refs(p,r[None],length)['P']
    visit=np.ones(1)
    lo=0
    directions=[]
    for _ in range(length):
        hi=lo+len(visit)
        directions.append(visit[:,None]*(p-q)[0,lo:hi])
        visit=(visit[:,None]*p[0,lo:hi]).ravel()
        lo=hi
    return torch.tensor(np.concatenate(directions)*(.1/length))

def readouts(z,r,length):
    prob=torch.ones(1,dtype=z.dtype)
    lo=0
    for _ in range(length):
        hi=lo+len(prob)
        prob=(prob[:,None]*z[lo:hi].softmax(-1)).flatten()
        lo=hi
    h,m=[prob[r==k].sum() for k in (0,2)]
    return (m/h).log(),m

def main(kind):
    torch.set_num_threads(2)
    assert kind in ('three','ar')
    start=time.monotonic()
    net,params,r,length,logits,serial=setup(SimpleNamespace(kind=kind,seed=SEEDS[0],device='cpu'))
    serial(0)
    with open('validation/receipts.csv') as f:
        hashes={int(row['seed']):row['init'] for row in csv.DictReader(f) if row['format']==kind}
    assert stamp(params)==hashes[SEEDS[0]]
    mods=[m for m in net.modules() if isinstance(m,Adapter)]
    assert len(mods)==56
    stack=[[m.a.weight.detach()] for m in mods]
    for s in SEEDS[1:]:
        torch.manual_seed(s)
        new=[Adapter(m.base) for m in mods]
        assert stamp([p for m in new for p in (m.a.weight,m.b.weight)])==hashes[s]
        for col,m in zip(stack,new):col.append(m.a.weight.detach())
    print('30 initialization fingerprints match',kind)
    # Reference check on one source and one held-out response with the
    # original rank-eight implementation, before stacking.
    z=logits([0])[0]
    g=torch.autograd.grad(z,params,source(z,r[0],length))
    assert all(not torch.count_nonzero(a) for a in g[::2])
    z=logits([64])[0]
    ref=np.array([dot(g[1::2],torch.autograd.grad(v,params,retain_graph=True)[1::2])[0]
                  for v in readouts(z,r[64],length)])
    del z,g
    for m,col in zip(mods,stack):
        m.a.weight=torch.nn.Parameter(torch.cat(col),requires_grad=False)
        m.b.weight=torch.nn.Parameter(torch.zeros(m.b.out_features,8*len(SEEDS)))
    up=[m.b.weight for m in mods]
    serial(0)
    z=logits([0])[0]
    example=torch.autograd.grad(z,up,source(z,r[0],length))
    z=logits([64])[0]
    test=np.array([dot(example,torch.autograd.grad(v,up,retain_graph=True))[0]
                  for v in readouts(z,r[64],length)])
    print('rank-eight check',ref,test)
    np.testing.assert_allclose(ref,test,rtol=3e-4,atol=2e-8)
    del z,example
    mean=[torch.zeros_like(p,dtype=torch.float64) for p in up]
    rows=[]
    for i in range(116):
        z=logits([i])[0]
        mh,m=readouts(z,r[i],length)
        if i<64:
            g=torch.autograd.grad(z,up,source(z,r[i],length),retain_graph=True)
            for x,y in zip(mean,g):x.add_(y,alpha=1/64)
            v=dot(g,torch.autograd.grad(mh,up))
            del g
            entries=[('self','MH',v)]
        else:
            entries=[('test','MH',dot(mean,torch.autograd.grad(mh,up,retain_graph=True))),
                     ('test','M',dot(mean,torch.autograd.grad(m,up)))]
        for panel,key,values in entries:
            assert len(values)==30 and np.isfinite(values).all()
            for s,x in zip(SEEDS,values):
                rows.append(dict(format=kind,panel=panel,idx=i,metric=key,seed=s,slope=x))
        if i%16==0:print(i,time.monotonic()-start)
    with open('results/slopes-'+kind+'.csv','x') as out:
        w=csv.DictWriter(out,fieldnames=rows[0])
        w.writeheader()
        w.writerows(rows)
    print('done',time.monotonic()-start)
if __name__=='__main__':main(sys.argv[1])
