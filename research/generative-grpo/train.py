"""Small on-policy GRPO for frozen Qwen prefix features and a shared digit head."""
import argparse
from pathlib import Path
import json
import numpy as np
from tree import load, softmax, refs, aggregate, leaves
from tasks import strings


CELLS = ("A0","P0","B0","A+","P+","As","Ps","Af","Pf","Az","Pz")
PAY = {"0":[0,-1.7,0], "+":[0,-1.7,.3], "s":[0,-1.7,-1.7],
       "f":[0,0,0], "z":[0,-1.7,0]}


def advantage(reward):
    return (reward-reward.mean(1,keepdims=True))/(reward.std(1,ddof=1,keepdims=True)+1e-4)


def sample(features, z, w, prompt_ids, uniform):
    # All rows represent independent optimizer states. Column = trajectory in group.
    row = np.arange(len(w))[:,None]
    node = np.zeros(uniform.shape[:2],dtype=int)
    history = []
    for u in uniform.transpose(2,0,1):
        x = features[prompt_ids[:,None],node]
        logits = z[prompt_ids[:,None],node] + x @ w
        p = softmax(logits)
        token = (u[...,None] >= p.cumsum(-1)[...,:-1]).sum(-1)
        history.append((node,token,p,x))
        node = 1+node*p.shape[-1]+token
    nodes,tokens,probs,inputs = [np.stack(s,axis=2) for s in zip(*history)]
    return nodes,tokens,probs,inputs,node-z.shape[1]


def gradient(x, probs, tokens, q, adv, kappa):
    # At ratio=1 (one step), clipping is inactive. k3=u-log(u)-1, u=q/p.
    # Return ascent, including sequence AND within-sequence averages.
    chosen = np.take_along_axis(probs,tokens[...,None],axis=-1)[...,0]
    ratio = q/chosen
    scale = adv[...,None]+kappa[:,None,None]*(ratio-1)
    score = np.eye(probs.shape[-1])[tokens]-probs
    g = np.einsum("bgtd,bgtv->bdv",x,score*scale[...,None]) / np.prod(tokens.shape[1:])
    return g,ratio


def features(h, rank):
    # Fixed random projection shared by all cells. Each row has unit RMS.
    x = h.astype(float)
    if rank:
        v = np.random.default_rng(591376).normal(size=(x.shape[-1],rank))
        x = x @ v
    return x/np.sqrt((x*x).mean(-1,keepdims=True))


def metrics(w,x,z,r,extra,length):
    # Exact held-out marginalization. Keep per-example numbers and log ratios.
    values = []
    for i in range(len(x)):
        probs = softmax(z[i]+x[i] @ w)
        seq = leaves(probs,length)
        np.testing.assert_allclose(seq.sum(1),1.,atol=1e-12,rtol=0.)
        h,f,m = aggregate(seq,r[i]).T
        subtype = (seq*extra[i]).sum(1)
        values.append(np.stack([h,f,m,np.log(m/h),np.log(f/h),np.log(m/f),
                                m/(m+f),subtype,m/(m+h)],axis=-1))
    return np.stack(values,axis=1)


NAMES = ["H","F","M","MH","FH","MF","error_share","within_input_M","accepted_share"]


def run(a):
    task,xs,r,raw,h = load(a.data)
    length = len(xs[0])
    x = features(h,a.rank)
    z = raw/a.temp
    n = a.ntrain
    assert 0 < n < len(xs) and a.steps >= 2 and a.temp > 0
    full = strings("0123456789",length)
    extra = np.array([[set(y)<=set(s) for y in full] for s in xs]) & (r==2)
    ref = refs(softmax(z[:n]),r[:n],length)
    cells = a.cells
    assert len(set(cells))==len(cells)
    b,c = a.blocks,len(cells)
    seeds = a.seed + 10*np.arange(b)
    order = np.stack([np.random.default_rng(s+1).integers(n,size=a.steps) for s in seeds])
    u = np.stack([np.random.default_rng(s+2).random((a.steps,8,length)) for s in seeds])
    bank = np.stack([ref[key] for key in "APB"])
    which = np.tile(["APB".index(k[0]) for k in cells],b)
    rewards = np.tile([PAY[k[1]] for k in cells],(b,1))
    kappa = np.tile([a.kappa if k[1]!="z" else 0 for k in cells],b)
    w = np.zeros((b*c,x.shape[-1],10))
    first = np.zeros_like(w)
    second = np.zeros_like(w)
    ticks = sorted({0,a.steps//4,a.steps//2,a.steps})
    reads, draws, logp, logref = [], [], [], []
    row = np.arange(b*c)[:,None]
    for t in range(a.steps+1):
        if t in ticks:
            v = metrics(w,x[n:],z[n:],r[n:],extra[n:],length)
            reads.append(v.reshape(b,c,len(xs)-n,-1))
        if t==a.steps:
            break
        ids = np.repeat(order[:,t],c)
        uniforms = np.repeat(u[:,t],c,axis=0)
        nodes,tokens,p,states,leaf = sample(x,z,w,ids,uniforms)
        q = bank[which[:,None,None],ids[:,None,None],nodes,tokens]
        label = r[ids[:,None],leaf]
        adv = advantage(rewards[row,label])
        g,ratio = gradient(states,p,tokens,q,adv,kappa)
        if not np.isfinite(g).all():
            raise FloatingPointError(t)
        first = .9*first+.1*g
        second = .999*second+.001*g*g
        w += a.lr*(first/(1-.9**(t+1)))/(np.sqrt(second/(1-.999**(t+1)))+1e-8)
        draws.append(leaf.reshape(b,c,8))
        logref.append(np.log(q).astype(np.float32))
        logp.append(np.log(q/ratio).astype(np.float32))
    draws = np.array(draws)
    reads = np.array(reads)
    assert (draws[0]==draws[0,:,:1]).all()
    if {"Az","Pz"} <= set(cells):
        for arr in (draws,reads):
            np.testing.assert_array_equal(arr[:,:,cells.index("Az")],arr[:,:,cells.index("Pz")])
    if "Af" in cells:
        np.testing.assert_array_equal(reads[:,: ,cells.index("Af")],np.broadcast_to(
            reads[0,:,cells.index("Af")],reads[:,:,cells.index("Af")].shape))
    print(task, "train",xs[:n],"test",xs[n:])
    print("Final held-out H F M MH FH MF error_share within_input_M accepted_share")
    print("init",reads[0,:,0].mean((0,1)).round(6))
    for k,item in enumerate(cells):
        print(item, reads[-1,:,k].mean((0,1)).round(6))
    for left,right in [("A0","P0"),("A0","B0"),("A+","P+"),("As","Ps"),("Af","Pf")]:
        if {left,right}<=set(cells):
            d=(reads[-1,:,cells.index(left)]-reads[-1,:,cells.index(right)]).mean(1)
            print(left,right,d.mean(0).round(6),"wins",(d>0).sum(0))
    with a.out.open("xb") as f:
        np.savez_compressed(f,config=json.dumps(vars(a),default=str),xs=xs,seeds=seeds,
                 task=task,ticks=ticks,reads=reads,metrics=NAMES,order=order,cells=cells,
                 draws=draws.astype(np.int32),logref=logref,logp=logp,weights=w)


if __name__=="__main__":
    p = argparse.ArgumentParser()
    p.add_argument("data",type=Path)
    p.add_argument("out",type=Path)
    p.add_argument("--temp",type=float,default=3.)
    p.add_argument("--blocks",type=int,default=4)
    p.add_argument("--seed",type=int,default=639201)
    p.add_argument("--steps",type=int,default=100)
    p.add_argument("--ntrain",type=int,required=True)
    p.add_argument("--rank",type=int,default=64)
    p.add_argument("--lr",type=float,default=.003)
    p.add_argument("--kappa",type=float,default=.1)
    p.add_argument("--cells",nargs="+",choices=CELLS,default=CELLS)
    run(p.parse_args())
