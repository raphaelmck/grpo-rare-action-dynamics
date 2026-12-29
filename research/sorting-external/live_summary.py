"""Validate completed live outputs, CDF at initialization and all fixed path references."""
from pathlib import Path
import numpy as np
from panels import choice,digits
from tasks import roles
from tree import softmax,leaves,aggregate,refs
from summarize import metrics,names,save,D
from decomposition import parts

def inspect(root,seed,ar,steps):
    z0=np.load(root/'baseline.npy')
    if ar:
        r=roles('sort',digits(),['0123456789']*180)[:len(z0)]
        length=3
    else:
        r=np.argsort([v['roles'] for v in choice()],1)
        length=1
    ref=refs(softmax(z0[:64]),r[:64],length)
    levels={}
    for key in 'AP':
        assert (root/f'{key}.pt').stat().st_size>1605632*4
        with np.load(root/f'{key}.npz') as f:
            order=np.random.default_rng(seed+1).integers(64,size=steps)
            u=np.random.default_rng(seed+2).random((steps,8,3))[:,:,:length]
            np.testing.assert_equal(order,f['order'])
            np.testing.assert_equal(u,f['u'])
            assert np.isfinite(f['norm']).all() and f['norm'].max()>0
            token=f['leaf']
            # Check every path's reference by independent leaf sums.
            p=leaves(softmax(z0[:64]),length)
            if key=='P':
                b=(p*(r[:64]==1)).sum(1,keepdims=True)
                p=p*np.where(r[:64]==1,.1,(1-.1*b)/(1-b))
            np.testing.assert_allclose(p[order[:,None],token],np.exp(f['lq'].sum(2)),rtol=1e-10,atol=0)
            for t in range(length):
                width=10**(length-1-t)
                tab=p.reshape(len(p),-1,width).sum(2)
                child=tab[order[:,None],token//width]
                parent=tab.reshape(len(p),-1,z0.shape[-1]).sum(2)[order[:,None],token//(width*z0.shape[-1])]
                np.testing.assert_allclose(child/parent,np.exp(f['lq'][:,:,t]),rtol=1e-10,atol=0)
            for j in range(8):
                ix=0
                for t in range(length):
                    prob=softmax(z0[order[0],ix])
                    y=next(k for k,cut in enumerate(np.cumsum(prob)) if cut>u[0,j,t])
                    np.testing.assert_allclose(np.log(prob[y]),f['lp'][0,j,t],atol=1e-12)
                    ix=ix*len(prob)+1+y
                assert ix-z0.shape[1]==token[0,j]
            # Visit counts include rejected and accepted errors.
            labels=r[order[:,None],token]
            print(root,key,'HFM counts',np.bincount(labels.flatten(),minlength=3),'norm max',f['norm'].max())
        for t in sorted({0,1,steps}|{v for v in (10,25,50) if v<steps}):
            if t==0:
                idx=np.arange(len(z0));z=z0
            else:
                with np.load(root/f'{key}{t}.npz') as file:
                    idx=file['idx'];z=file['z']
                    np.testing.assert_allclose(aggregate(leaves(softmax(z),length),r[idx]),file['hfm'],atol=1e-14)
            if t in (0,steps):np.testing.assert_equal(idx,np.arange(len(z0)))
            p=leaves(softmax(z),length)
            np.testing.assert_allclose(p.sum(1),1.,atol=1e-12)
            v=metrics(aggregate(p,r[idx]))
            if ar:
                c=parts(z0[idx],r[idx],z)
                v=np.column_stack([v,c[:,:2]])
            else:
                base=metrics(aggregate(softmax(z0[idx,0]),r[idx]))
                v=np.column_stack([v,v[:,3]-base[:,3],np.zeros(len(idx))])
            for panel,select in [('train',idx<64),('test',(idx>=64)&(idx<116)),('reordered',idx>=116)]:
                if select.any():levels.setdefault((t,panel,select.sum()),[]).append(v[select].mean(0))
    rows=[]
    for (t,panel,n),(a,p) in levels.items():
        np.testing.assert_allclose((a-p)[3],(a-p)[6:].sum(),atol=1e-12)
        for k,y,b in zip(names+['fixed','mix'],a,p):
            rows.append(dict(kind=root.name,seed=seed,t=t,panel=panel,n=n,metric=k,A=y,P=b,delta=y-b))
        if t==steps:print(root,panel,n,'delta',(a-p).round(6))
    return rows

if __name__=='__main__':
    import sys
    rows=inspect(D/'pilotlive',815101,True,5)
    for seed in map(int,sys.argv[1:]):
        for key in ('live','choice'):
            rows+=inspect(D/f'{key}{seed}',seed,key=='live',100)
    save('live.csv',rows)
