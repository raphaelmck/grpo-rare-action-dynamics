"""Rebuild all head tables from evidence. Intervals resample complete pairs."""
import numpy as np
from pathlib import Path
import csv,math,functools
from head import data
from tree import aggregate,leaves,softmax
from decomposition import parts
from panels import digits
D=Path('private')
R=Path('results')
def save(name,rows):
    with (R/name).open('w',newline='') as f:
        out=csv.DictWriter(f,fieldnames=rows[0].keys())
        out.writeheader()
        out.writerows(rows)

def metrics(p):
    h,f,m=np.moveaxis(p,-1,0)
    return np.stack([100*h,100*f,100*m,np.log(m/h),np.log(f/h),np.log(m/f)],-1)
names=['H_pp','F_pp','M_pp','MH','FH','MF']
@functools.lru_cache(None)
def boot(n):
    return np.random.default_rng(855001).multinomial(n,np.full(n,1/n),size=20000).astype(float)/n

def stats(x):
    n=len(x)
    return np.quantile(boot(n)@x,[.025,.975],axis=0)

def summary(tags,v,fields):
    # v: seed, arm, outcome
    a,p=v[:,0],v[:,1]
    d=a-p
    lo,hi=stats(d)
    return [dict(**tags,measure=k,n=len(a),A=a[:,j].mean(),P=p[:,j].mean(),delta=d[:,j].mean(),
                 low=lo[j],high=hi[j],positive=sum(d[:,j]>0),tie=sum(d[:,j]==0)) for j,k in enumerate(fields)]

def historical():
    x,z,r,n,end=data('ar')
    with np.load('../sorting-transfer-check/private/out.npz') as prev:
        w=prev['weights'].reshape(30,8,64,10)[:,:2].reshape(60,64,10)
        old=prev['reads'][-1,:,:2,:,:3]
    change=[]
    for i in range(len(x)):
        y=z[i]+x[i]@w
        if i>=n:
            np.testing.assert_allclose(aggregate(leaves(softmax(y),3),r[i]),old[:,:,i-n].reshape(60,3),atol=1e-13)
        change.append(parts(z[i],r[i],y))
    return np.stack(change,1)

def files(kind,group):
    if group=='rep': return [f'rep{j}{kind}' for j in range(8)]
    if group=='ctrl':return [f'ctrl{j}{kind}' for j in range(2)]
    return [group+kind]

def analyze():
    rows=[];slopes=[];decomp=[];blocks=[];influence=[];diffs={}
    for kind in ['five','three','matched','ar']:
        for group in ['p','main','small','sgd','flat','center','zero','rep','ctrl']:
            fs=files(kind,group)
            reads=[];seeds=[];visited=[]
            for fname in fs:
                with np.load(D/(fname+'.npz')) as f:
                    ticks=f['ticks']
                    n,end=int(f['n']),int(f['end'])
                    reads.append(f['reads'])
                    seeds.extend(f['seeds'])
                    visited.extend(np.unique(v[:100]) for v in f['order'])
                    if group in ['main','center']:
                        local,pooled=f['local'],f['mean']
            assert len(set(seeds))==len(seeds)
            reads=np.concatenate(reads,1)
            assert np.isfinite(reads).all() and (reads>0).all()
            panels={'train':slice(n),'test':slice(n,end)}
            if kind!='five':panels['reordered']=slice(end,None)
            if group in ['main','center']:
                for tag,arr in [('self',local)]+[(s,pooled[sl]) for s,sl in panels.items()]:
                    for j,k in enumerate(['M','MH','F','FH','MF']):
                        slopes.append(dict(kind=kind,group=group,panel=tag,metric=k,mean=arr[:,j].mean(),positive=sum(arr[:,j]>0),n=len(arr)))
            if kind=='ar' and group not in ('p','zero'):
                chunks=[(group,np.concatenate([np.load(D/(s+'-parts.npy')).reshape(-1,2,180,3) for s in fs]))]
                if group=='main':chunks.append(('original30',historical().reshape(-1,2,180,3)))
                for label,a in chunks:
                    for panel,sl in panels.items():
                        decomp.extend(summary(dict(group=label,panel=panel),a[:,:,sl].mean(2),['fixed','mix','total']))
            for t,arr in zip(ticks,reads):
                scores=metrics(arr)
                for panel,sl in panels.items():
                    v=scores[:,:,sl].mean(2)
                    tags=dict(kind=kind,group=group,t=t,panel=panel)
                    rows.extend(summary(tags,v,names))
                    if t in (100,300,600) and group in ('rep','ctrl','main'):
                        delta=v[:,0]-v[:,1]
                        if t==100 and panel=='test':diffs[kind,group]=delta
                        for seed,pair in zip(seeds,delta):
                            blocks.append(dict(**tags,seed=seed,**dict(zip(names,pair))))
                        if panel=='test':
                            d=(scores[:,0,sl]-scores[:,1,sl]).mean(0)
                            for i,val in enumerate(d):
                                influence.append(dict(**tags,index=n+i,source=digits()[n+i] if kind!='five' else '',**dict(zip(names,val))))
                if t==100:
                    v=np.stack([a[:,idx,:].mean(1) for a,idx in zip(scores,visited)])
                    rows.extend(summary(dict(kind=kind,group=group,t=t,panel='visited'),v,names))
    comparisons=[]
    for g in ['main','rep','ctrl']:
        for a,b in [('matched','three'),('matched','ar'),('three','ar')]:
            comparisons.extend(summary(dict(group=g,contrast=a+' minus '+b),np.stack([diffs[a,g],diffs[b,g]],1),names))
    save('contrasts.csv',rows)
    save('components.csv',decomp)
    save('slopes.csv',slopes)
    save('blocks.csv',blocks)
    save('targets.csv',influence)
    save('interactions.csv',comparisons)
    for row in rows+decomp+comparisons:
        if row.get('panel','test')=='test' and row.get('t',100) in (100,300,600) and row['group'] in ('original30','rep','ctrl') and row['measure'] in ('M_pp','MH','total','fixed','mix'):
            print(*[round(v,5) if isinstance(v,float) else v for v in row.values()])
if __name__=='__main__':analyze()
