"""Interventions after the archive decomposition. All rotations evaluate back in original coordinates."""
import numpy as np
from transfer_check import x,L,D,split,gap,test
from transfer_paths import run

e = x[:64,0].mean(0)
print('coherence',np.linalg.norm(e)/8)
e /= np.linalg.norm(e)
u = e-np.eye(64)[0]
R = np.eye(64)-2*np.outer(u,u)/(u@u)
np.testing.assert_allclose(R@e,np.eye(64)[0],atol=1e-14)
np.testing.assert_allclose(R@R.T,np.eye(64),atol=1e-14)
xr = x@R
def project(w):
    return e[:,None]*(e@w)[:,None,:]

def run_batch(s,**kw):
    w = run(s,**kw)
    aligned = R@run(s,features=xr,**kw)
    shared = project(w)
    return np.stack([gap(split(a,test)) for a in [w,shared,w-shared,aligned,project(aligned)]],axis=1)

def stats(v):
    rng = np.random.default_rng(128453)
    ind = rng.integers(len(v),size=(10000,len(v)))
    print('total, linear, norm, mix, Mpp')
    for name,row in zip(['full','shared','residual','aligned','aligned shared','aligned minus full','nonadditive'],
                        [*v.transpose(1,0,2),v[:,3]-v[:,0],v[:,0]-v[:,1]-v[:,2]]):
        print(name, row.mean(0).round(6))
        print('95% total, mix',np.quantile(row[:,[0,3]][ind].mean(1),[.025,.975],axis=0).round(6).T.tolist())

if __name__ == '__main__':
    d = D.sum(0)
    for a in [d,project(d),d-project(d)]:
        print('same, transfer',(a*L[:64]).sum((1,2)).mean(), (a.mean(0)*L[test].mean(0)).sum())
    for name,seeds in [('archive',7363001+10*np.arange(30)),('new',8379001+10*np.arange(192))]:
        print(name)
        v = np.concatenate([run_batch(b) for b in np.array_split(seeds,len(seeds)//30)])
        stats(v)
        if name=='new':
            header = ','.join(i+'_'+j for i in ['full','shared','residual','aligned','aligned_shared']
                              for j in ['total','linear','norm','mix','Mpp'])
            np.savetxt('transfer_geometry.csv',np.column_stack([seeds,v.reshape(len(seeds),-1)]),
                       delimiter=',',fmt=['%d']+['%.14g']*25,header='seed,'+header,comments='')
    seeds = 8379001+10*np.arange(32)
    for rate in [.003,.03]:
        w = run(seeds,opt='sgd',rate=rate)
        rot = R@run(seeds,opt='sgd',rate=rate,features=xr)
        print('SGD',rate,'max abs',np.max(abs(w-rot)),'mean A-P',gap(split(w,test)).mean(0))
        np.testing.assert_allclose(w,rot,atol=1e-12,rtol=0.)
