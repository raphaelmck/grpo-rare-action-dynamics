"""Live initial Jacobian products. Fixed first eight training and unseen prompts."""
import torch
import numpy as np
from types import SimpleNamespace
import sys
from live import setup
from tree import softmax,refs

def measure(kind,seed):
    torch.set_num_threads(1)
    net,params,r,length,logits,serial=setup(SimpleNamespace(kind=kind,seed=seed,device='cpu'))
    train=list(range(8))
    test=list(range(64,72))
    grads=[]
    scores=[]
    def vjp(z,v):
        parts=torch.autograd.grad(z,params,grad_outputs=v,retain_graph=True)
        return torch.cat([p.detach().flatten() for p in parts])
    for i in train+test:
        z=logits([i])[0]
        if i in train:
            p=softmax(z.detach().numpy()[None])
            q=refs(p,r[[i]],length)['P']
            visit=np.ones(1)
            offset=0
            ds=[]
            for _ in range(length):
                nxt=offset+len(visit)
                ds.append(visit[:,None]*(p-q)[0,offset:nxt])
                visit=(visit[:,None]*p[0,offset:nxt]).ravel()
                offset=nxt
            grads.append(vjp(z,torch.tensor(np.concatenate(ds)*.1/length)))
        l=z.log_softmax(-1)
        prob=torch.ones(1,dtype=z.dtype)
        offset=0
        for _ in range(length):
            nxt=offset+len(prob)
            prob=(prob[:,None]*l[offset:nxt].exp()).flatten()
            offset=nxt
        h,f,m=[prob[r[i]==j].sum() for j in range(3)]
        a=[torch.autograd.grad(y,z,retain_graph=True)[0] for y in ((m/h).log(),m,f)]
        scores.append(torch.stack([vjp(z,v) for v in a]))
        del z,l,h,f,m,prob
    table=(torch.stack(scores).double()@torch.stack(grads).double().T).numpy()
    same=np.stack([table[i,:,i] for i in train])
    print(kind,seed,'MH M F same',same.mean(0),'positive',(same>0).sum(0),'test',table[8:].mean((0,2)))
    np.save(f'private/initial-{kind}-{seed}.npy',table)
    # Restore the first complete pair on three prompts, including a reordered one.
    key='live' if kind=='ar' else 'choice'
    idx=[0,64,116]
    with torch.no_grad():
        for arm in 'AP':
            root=f'private/{key}{seed}/{arm}'
            saved=torch.load(root+'.pt',weights_only=True,map_location='cpu')
            params=dict((k,p) for k,p in net.named_parameters() if p.requires_grad)
            assert saved.keys()==params.keys()
            for k,p in params.items():p.copy_(saved[k])
            z=np.stack([logits([i])[0].numpy() for i in idx])
            np.testing.assert_array_equal(z,np.load(root+'100.npz')['z'][idx])
            print('adapter reload exact',arm,idx)

if __name__=='__main__':measure(sys.argv[1],int(sys.argv[2]))
