"""Non-scientific fixture. Full 30-block report, reconstruction and gradient tests."""
import csv, tempfile
from pathlib import Path
import numpy as np
from scipy.stats import t as student
from inference import pvalue29,analyze
from paired import *
from tree import aggregate

def identity():
    rng=np.random.default_rng(41321)
    for k in KINDS:
        shape=(180,111,10) if k=='ar' else (180,1,3)
        z=rng.normal(size=shape)
        p0=probabilities(z)
        r=labels(k)
        p=probabilities(z+rng.normal(size=shape))
        score,(w,L,C)=readout(p0,p,r)
        if k=='three':
            np.testing.assert_allclose(C,0.,atol=1e-14)
        else:
            assert (C.sum(1)>0).all()
        for i in TEST:
            correct,=np.flatnonzero(r[i]==0)
            a=p0[i,r[i]==2]; b=p[i,r[i]==2]
            odds=np.log(b.sum()/p[i,correct])-np.log(a.sum()/p0[i,correct])
            np.testing.assert_allclose(L[i]+C[i],w[i]*odds,atol=1e-13)
        raw=np.load('../private/main'+k+'.npz')
        from head import data
        from contextlib import chdir
        with chdir('..'):
            x,logit,rr,_,_=data(k)
        ckpt,draws=fit(x,logit,rr,816001)
        np.testing.assert_array_equal(draws,raw['draws'][:100,:2])
        for tick,w in ckpt.items():
            pos=list(raw['ticks']).index(tick)
            for i in range(2):
                pred=aggregate(probabilities(logit+x@w[i]),rr)
                np.testing.assert_allclose(pred,raw['reads'][pos,0,i],atol=1e-12,rtol=0.)
    print('Independent leaf identities and prior head checkpoints passed')

def stats():
    for v in (0.,.01,.5,1.9,3.,9.,16.):
        np.testing.assert_allclose(pvalue29(v),2*student.sf(v,29),atol=1e-12,rtol=1e-11)
    rng=np.random.default_rng(845555)
    y=rng.normal(size=(30,6,5,2,180,8))
    y[...,0]=y[...,1]+y[...,2]
    y[:,0]=0
    with tempfile.TemporaryDirectory() as tmp:
        tmp=Path(tmp)
        analyze(y,SEEDS,TICKS,tmp)
        v=y[:,-1,:,:,64:116,0]
        d=v[:,:,:, :].mean(-1)
        b=d[:,:,0]-d[:,:,1]
        z=b[:,0]-b[:,1]-b[:,2]+b[:,3]
        rows=list(csv.DictReader((tmp/'estimates.csv').open()))
        primary,=[a for a in rows if a['primary_p']]
        np.testing.assert_allclose(float(primary['mean']),z.mean(),atol=1e-14)
        np.testing.assert_allclose(float(primary['primary_p']),2*student.sf(abs(z.mean())/z.std(ddof=1)*np.sqrt(30),29))
        per=v[:,0,0]-v[:,0,1]-v[:,1,0]+v[:,1,1]-v[:,2,0]+v[:,2,1]+v[:,3,0]-v[:,3,1]
        with (tmp/'influence.csv').open() as f:
            loo=[float(a['without']) for a in csv.DictReader(f) if a['contrast']=='interaction' and a['metric']=='MH']
        np.testing.assert_allclose(loo,[np.delete(per,i,axis=1).mean() for i in range(52)],atol=2e-14)
        print('30-block synthetic pipeline, interaction, Student test and target deletions passed')
if __name__=='__main__':identity();stats()
