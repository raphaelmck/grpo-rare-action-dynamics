"""Fresh sorting split. Use the existing frozen feature pipeline without modifying it."""
from pathlib import Path
import numpy as np
from scipy.stats import binomtest
from train import features, metrics, strings
from tree import load, refs, softmax
from local_response import contrast, slope
import csv
_,xs,r,raw,h=load(Path("private/cache/sort.npz"))
x=features(h,64)
z=raw/3
n=64
with np.load('private/out.npz') as res:
    assert list(xs)==list(res['xs'])
    cells=list(res['cells'])
    b=30
    w=res['weights']
    full=strings('0123456789',3)
    extra=np.array([[set(y)<=set(s) for y in full] for s in xs[:n]]) & (r[:n]==2)
    tr=metrics(w,x[:n],z[:n],r[:n],extra,3).reshape(b,len(cells),n,-1)
    final=np.concatenate([tr,res['reads'][-1]],axis=2)
    first=np.concatenate([metrics(np.zeros_like(w[:1]),x[:n],z[:n],r[:n],extra,3)[0],res['reads'][0,0,0]],axis=0)
    # Independent endpoint check using explicit base-10 path indices.
    ids=np.arange(1000)
    a,d,e=ids//100,ids//10%10,ids%10
    for i in [0,63,64,115,116,179]:
        p=softmax(z[i]+x[i]@w)
        m=p[:,0,a]*p[:,1+a,d]*p[:,11+a*10+d,e]
        true=int(''.join(sorted(xs[i])))
        hp=m[:,true]
        mp=m[:,(a<=d)&(d<=e)&(ids!=true)].sum(1)
        np.testing.assert_allclose(np.stack([hp,mp],1),final[:,:,i,:].reshape(len(w),-1)[:,[0,2]],atol=2e-13,rtol=0.)
    assert np.array_equal(final[:,cells.index("Az")],final[:,cells.index("Pz")])
    np.testing.assert_allclose(final[:,cells.index('Af')]-first,0,atol=1e-14)
    print('Checks passed: flat A, zero-KL draws and full evaluation, independently enumerated endpoints on six displays.')
    print('Minimum / mean / maximum distinct input prompts actually sampled',np.quantile([len(set(s)) for s in res['order']],[0,.5,1]),np.mean([len(set(s)) for s in res['order']]))
    order=res['order']
    for i,t in enumerate(res['ticks']):
        print('Unseen step',t,'A0-P0 H,F,M,logMH', (res['reads'][i,:,0,:52,:4]-res['reads'][i,:,1,:52,:4]).mean((0,1)))
rng=np.random.default_rng(7363456)
ix=rng.integers(b,size=(20000,b))
panels={'training':slice(0,64),'unseen':slice(64,116),'reordered':slice(116,180)}
q=softmax(z)
prop=refs(q,r,3)['P']
g=contrast(x,q,prop,.1,3).sum(0)
local=slope(z,np.einsum('int,itv->inv',x,g),r,3)
pooled=slope(z,x@g[:n].mean(0),r,3)
with open('by_target.csv','x') as out,open('paired.csv','x') as paired:
    wr=csv.writer(out); wr.writerow(['panel','input','initial_M','initial_H','same_input_dMH','train_avg_dMH','A0-P0_M','A0-P0_MH'])
    wp=csv.writer(paired);wp.writerow(['panel','seed','A0_M','P0_M','A0_MH','P0_MH'])
    for name,s in panels.items():
        v=final[:,:,s,:]
        print(name,'initial H,F,M,logMH',first[s,:4].mean(0))
        print('initial MH slope: local mean, positive, pooled mean, positive',local[s,1].mean(),sum(local[s,1]>0),pooled[s,1].mean(),sum(pooled[s,1]>0))
        for k,cell in enumerate(cells):
            print(name,cell,v[:,k,:,:4].mean((0,1)).round(7))
        for k in range(0,len(cells),2):
            diff=v[:,k]-v[:,k+1]
            for j,metric in [(3,'MH'),(2,'M')]:
                vals=diff[:,:,j].mean(1)
                wins=sum(vals>0); count=sum(vals!=0)
                per=diff[:,:,j].mean(0)
                loo=(per.sum()-per)/(len(per)-1)
                print(name,cells[k],metric,'mean',round(vals.mean(),7),'CI',np.quantile(vals[ix].mean(1),[.025,.975]).round(7),'positive',wins,'p',round(binomtest(wins,count).pvalue,7) if count else 1,'item+',sum(per>0),'loo',np.array([loo.min(),loo.max()]).round(6))
        for i,k in enumerate(range(s.start,s.stop)):
            wr.writerow([name,xs[k],first[k,2],first[k,0],local[k,1],pooled[k,1],*(v[:,0,i,2:4]-v[:,1,i,2:4]).mean(0)])
        for k,pair in enumerate(v[:,:2].mean(2)):
            wp.writerow([name,7363001+10*k,*pair[:,2],*pair[:,3]])
