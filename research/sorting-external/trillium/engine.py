"""One causal packed forward per live step, no hidden-state cache. Torch only LoRA."""
import argparse, os, time, hashlib, json, transformers
from train import features
from pathlib import Path
import numpy as np
import torch
from torch import nn
from transformers import AutoModelForCausalLM,AutoTokenizer
from panels import digits,choice
from extract import pack, verify
from tasks import roles
from tree import softmax,refs,leaves,aggregate

class Adapter(nn.Module):
    def __init__(self,layer):
        super().__init__()
        self.base=layer
        self.a=nn.Linear(layer.in_features,8,bias=False)
        self.b=nn.Linear(8,layer.out_features,bias=False)
        nn.init.zeros_(self.b.weight)
    def forward(self,x):
        return self.base(x)+2*self.b(self.a(x.float())).to(x.dtype)

def setup(a):
    device=a.device
    dtype=torch.float32 if device=='cpu' else torch.bfloat16
    if device=='cuda':
        assert torch.cuda.device_count()==1 and 'H100' in torch.cuda.get_device_name()
    model=Path(os.environ['MODEL'])
    verify(model)
    tok=AutoTokenizer.from_pretrained(model,local_files_only=True)
    net=AutoModelForCausalLM.from_pretrained(model,local_files_only=True,dtype=dtype,attn_implementation='eager').eval()
    net.requires_grad_(False)
    torch.manual_seed(a.seed)
    for layer in net.model.layers:
        att=layer.self_attn
        att.q_proj=Adapter(att.q_proj)
        att.v_proj=Adapter(att.v_proj)
    net.eval().to(device)
    params=[p for p in net.parameters() if p.requires_grad]
    assert sum(p.numel() for p in params)==1605632 and all(p.dtype==torch.float32 for p in params)
    xs=digits()
    if a.kind=='ar':
        alphabet='0123456789'
        packs=[pack(tok,'sort',x,alphabet) for x in xs]
        r=roles('sort',xs,[alphabet]*len(xs))
        length=3
    else:
        letters=[tok.encode(c,add_special_tokens=False) for c in 'ABC']
        assert all(len(v)==1 for v in letters)
        packs=[]
        for row in choice():
            ids=tok.apply_chat_template([dict(role='user',content=row['content'])],tokenize=True,
                add_generation_prompt=True,enable_thinking=False,return_dict=False)
            n=len(ids)
            packs.append((list(ids),list(range(n)),torch.ones((n,n),dtype=torch.bool).tril(),
                          {'':n-1},[v[0] for v in letters]))
        r=np.argsort([v['roles'] for v in choice()],axis=1)
        length=1
    _,pos,mask,nodes,vocab=packs[0]
    assert all(p[1]==pos and torch.equal(p[2],mask) for p in packs)
    ids=torch.tensor([p[0] for p in packs],device=device)
    pos=torch.tensor([pos],device=device)
    bias=torch.zeros_like(mask,dtype=dtype).masked_fill_(~mask,torch.finfo(dtype).min)[None,None].to(device)
    w=net.lm_head.weight[vocab].float()
    def logits(indices, capture=None):
        h=net.model(input_ids=ids[indices],attention_mask=bias,position_ids=pos,use_cache=False).last_hidden_state
        final=h[:,nodes['']:].float()
        if capture is not None:
            capture.append(final.detach().cpu().numpy())
        return (final@w.T).double()/3
    @torch.no_grad()
    def serial(i):
        z=logits([i])[0]*3
        for path in ([xs[i][:-1],'99'] if length==3 else ['']):
            route=[nodes[path[:j]] for j in range(len(path)+1)]
            plain=torch.cat([ids[i,:nodes['']],ids[i,route]])
            y=net.model(input_ids=plain[None],use_cache=False).last_hidden_state[0,-length:].float()@w.T
            err=(y-z[np.array(route)-nodes['']]).abs().max().item()
            print('serial',i,path,err)
            serial.errors.append(err)
            assert err < (.005 if device=='cpu' else 1.)
    serial.errors=[]
    return net,params,r,length,logits,serial

def draw(z,q,r,u,kappa=.1):
    # Draw independently from each visited conditional, then use detached multipliers.
    p=softmax(z.detach().cpu().numpy())
    node=np.zeros(8,int)
    indices=[]
    for us in u.T:
        token=(us[:,None]>=p[node].cumsum(-1)[:,:-1]).sum(1)
        indices.append((node,token))
        node=1+node*p.shape[1]+token
    leaf=node-len(p)
    rew=np.where(r[leaf]==1,-1.7,0.)
    adv=(rew-rew.mean())/(rew.std(ddof=1)+.0001)
    n,y=[np.stack(v,axis=1) for v in zip(*indices)]
    lp=z.log_softmax(-1)[n,y]
    lq=torch.as_tensor(np.log(q[n,y]),device=z.device)
    d=lq-lp
    loss=(kappa*(d.exp()-d-1)-lp*torch.as_tensor(adv[:,None],device=z.device)).mean()
    return loss,leaf,lp.detach().cpu().numpy(),lq.cpu().numpy()

def main(a):
    start=time.monotonic()
    torch.set_num_threads(a.threads)
    assert __debug__ and a.steps in (2,100)
    assert a.device=='cpu' or a.steps==100
    a.out.mkdir(mode=0o700,parents=True,exist_ok=False)
    print(a,torch.__version__)
    net,params,r,length,logits,serial=setup(a)
    serial(0)
    @torch.no_grad()
    def read(idx,capture=None):
        return np.concatenate([logits([i],capture).cpu().numpy() for i in idx])
    indices=list(range(180))
    states=[]
    z0=read(indices,states)
    x=features(np.concatenate(states),64)
    del states
    np.save(a.out/'baseline.npy',z0)
    np.save(a.out/'x.npy',x)
    # Pin a checkable identity of both LoRA factors and paired training data.
    def fingerprint():
        digest=hashlib.sha256()
        for p in params:
            digest.update(p.detach().cpu().contiguous().numpy().tobytes())
        return digest.hexdigest()
    initial=fingerprint()
    stamps=dict(seed=a.seed,format=a.kind,steps=a.steps,device=a.device,init=initial,
                panel=digits(),torch=str(torch.__version__),numpy=np.__version__,
                transformers=transformers.__version__,job=os.getenv('SLURM_JOB_ID'),
                array=os.getenv('SLURM_ARRAY_JOB_ID'),task=os.getenv('SLURM_ARRAY_TASK_ID'),
                hardware=torch.cuda.get_device_name() if a.device=='cuda' else 'cpu',
                source=os.getenv('CROSS_DIGEST'))
    bank=refs(softmax(z0[:64]),r[:64],length)
    print('baseline seconds',time.monotonic()-start)
    init=[p.detach().clone() for p in params]
    order=np.random.default_rng(a.seed+1).integers(64,size=a.steps)
    u=np.random.default_rng(a.seed+2).random((a.steps,8,3))[:,:,:length]
    for key in 'AP':
        with torch.no_grad():
            for p,p0 in zip(params,init):p.copy_(p0)
        assert initial==fingerprint()
        opt=torch.optim.AdamW(params,lr=1e-5,weight_decay=0)
        trace=[]
        for t,i in enumerate(order,1):
            opt.zero_grad(set_to_none=True)
            z=logits([int(i)])[0]
            if t==1: np.testing.assert_array_equal(z.detach().cpu().numpy(),z0[i])
            loss,leaf,lp,lq=draw(z,bank[key][i],r[i],u[t-1])
            loss.backward()
            norm=torch.nn.utils.get_total_norm([p.grad for p in params],error_if_nonfinite=True).item()
            opt.step()
            trace.append((leaf,lp,lq,norm,z.detach().cpu().numpy()))
            if t%10==0 or t==1:print(key,t,'seconds',round(time.monotonic()-start,2),norm)
            if t in {1,10,25,50,100,a.steps}:
                idx=indices if a.steps==100 or t==a.steps else [0,1,2,3,64,65,66,67]
                zt=read(idx)
                hfm=aggregate(leaves(softmax(zt),length),r[idx])
                assert np.isfinite(zt).all()
                np.savez(a.out/f'{key}{t}.npz',idx=idx,z=zt,hfm=hfm)
            if t==1:serial(int(i))
        leaf,lp,lq,norm,pre=zip(*trace)
        np.savez(a.out/f'{key}.npz',order=order,u=u,leaf=leaf,lp=lp,lq=lq,norm=norm,pre=pre)
        torch.save({k:p.detach().cpu() for k,p in net.named_parameters() if p.requires_grad},a.out/f'{key}.pt')
        saved=torch.load(a.out/f'{key}.pt',map_location='cpu',weights_only=True)
        target={k:p for k,p in net.named_parameters() if p.requires_grad}
        assert saved.keys()==target.keys()
        stamps[key]=fingerprint()
        with torch.no_grad():
            for value in target.values():value.zero_()
            for k,value in target.items():value.copy_(saved[k])
        assert stamps[key]==fingerprint()
        checks=[0,64,116]
        np.testing.assert_array_equal(read(checks),zt[checks])
    stamps.update(seconds=time.monotonic()-start,serial=serial.errors)
    (a.out/'receipt.json').write_text(json.dumps(stamps,indent=2))
    print('done',stamps['seconds'])

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('out',type=Path)
    p.add_argument('--seed',type=int,required=True)
    p.add_argument('--device',choices=['cpu','cuda'],default='cpu')
    p.add_argument('--threads',type=int,default=6)
    p.add_argument('--kind',choices=['ar','three'],default='ar')
    p.add_argument('--steps',type=int,default=100)
    main(p.parse_args())
