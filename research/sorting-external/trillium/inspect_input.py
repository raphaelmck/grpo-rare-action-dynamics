"""Reconstruct one held-out input/stream from the private validated mirror.
Print the contrasts as JSON. Optionally save all 219 error-string contributions.
"""
import argparse, csv, json, hashlib
from pathlib import Path
import numpy as np

def inspect(root,seed,display,path=None):
    hashes=json.loads((root/'complete.json').read_text())['files']
    def load(f):
        name=f'{seed}/{f}.npz'
        assert hashlib.sha256((root/name).read_bytes()).hexdigest()==hashes[name]
        with np.load(root/name) as data:
            return dict(data)
    levels=load('levels')
    idx=list(levels['inputs']).index(display)
    assert 64<=idx<116
    target=''.join(sorted(display))
    result=dict(seed=seed,input=display,target=target,update=100)
    fields=list(levels['fields'])
    methods=list(levels['methods'])
    j=list(levels['ticks']).index(100)
    x=levels['levels'][j,:,:,idx]
    diff=dict(zip(methods,x[:,0]-x[:,1]))
    diff['interaction']=(diff['ar_lora']-diff['ar_head'])-(diff['three_lora']-diff['three_head'])
    result['A_minus_P']={k:dict(zip(fields,v)) for k,v in diff.items()}
    result['absolute_M_probability']={k:dict(zip(['A','P'],x[n,:,fields.index('M_pp')]/100)) for n,k in enumerate(methods)}
    rows=[]
    for k in ('ar_head','ar_lora'):
        a,b=[load(k+'-'+s) for s in 'AP']
        h=idx-64
        np.testing.assert_array_equal(a['strings'][h],b['strings'][h])
        np.testing.assert_array_equal(a['w0'][h],b['w0'][h])
        ids=a['strings'][h]
        l=a['L'][h]-b['L'][h]
        c=a['C'][h]-b['C'][h]
        np.testing.assert_allclose([l.sum(),c.sum(),(l+c).sum()],diff[k][[fields.index(m) for m in ['L','C','MH']]],atol=2e-11,rtol=0.)
        for t,y in enumerate(ids):
            rows.append(dict(seed=seed,input=display,target=target,method=k,string=f'{y:03d}',
                p0=a['p0'][h,y],p_A=a['p'][h,y],p_P=b['p'][h,y],w0=a['w0'][h,t],
                L_A=a['L'][h,t],L_P=b['L'][h,t],C_A=a['C'][h,t],C_P=b['C'][h,t],delta_L=l[t],delta_C=c[t]))
    if path:
        with path.open('x',newline='') as f:
            w=csv.DictWriter(f,fieldnames=rows[0])
            w.writeheader()
            w.writerows(rows)
    return result

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('seed',type=int)
    p.add_argument('display')
    p.add_argument('--root',type=Path,default=Path('private/science'))
    p.add_argument('--strings',type=Path)
    a=p.parse_args()
    print(json.dumps(inspect(a.root,a.seed,a.display,a.strings),indent=2))
