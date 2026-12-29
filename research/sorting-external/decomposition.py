"""Exact conditional-M decomposition. No fitting."""
import numpy as np
from pathlib import Path
from head import data
from tree import softmax,leaves,aggregate

def parts(z,r,zt):
    p0=leaves(softmax(z),3)
    p=leaves(softmax(zt),3)
    a=aggregate(p0,r)
    b=aggregate(p,r)
    w=p0*(r==2)/a[...,2,None]
    logshift=np.log(p/p0)
    fixed=(w*logshift).sum(-1)-np.log(b[...,0]/a[...,0])
    switch=(w*(np.log(b[...,2,None]/a[...,2,None])-logshift)).sum(-1)
    assert switch.min()>-1e-10
    total=np.log(b[...,2]/b[...,0])-np.log(a[...,2]/a[...,0])
    np.testing.assert_allclose(fixed+switch,total,atol=1e-11)
    return np.stack((fixed,switch,total),-1)

def head_parts(name):
    x,z,r,n,end=data('ar')
    with np.load(f'private/{name}.npz') as f:
        w=f['weights']
        target=f['reads'][-1].reshape(len(w),len(z),3)
    if 'center' in name:x=x-x[:n].mean((0,1))
    records=[]
    for i in range(len(x)):
        y=z[i]+x[i]@w
        np.testing.assert_allclose(aggregate(leaves(softmax(y),3),r[i]),target[:,i],atol=1e-13)
        records.append(parts(z[i],r[i],y))
    v=np.stack(records,1)
    np.save(f'private/{name}-parts.npy',v)
    for panel,idx in [('train',slice(n)),('test',slice(n,end)),('alt',slice(end,None))]:
        a=v[::2,idx].mean(1)
        p=v[1::2,idx].mean(1)
        print(name,panel,'A',a.mean(0).round(5),'P',p.mean(0).round(5),'A-P',(a-p).mean(0).round(5))
if __name__=='__main__':
    import sys
    for name in sys.argv[1:]:head_parts(name)
