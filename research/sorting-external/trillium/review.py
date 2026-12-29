"""Independent post-collection check. Operates on sealed analytical outputs only."""
import csv, gzip, hashlib, json, sys
from pathlib import Path
import numpy as np
from scipy.stats import ttest_1samp
from itertools import product

def read(path):
    with path.open() as f:
        return list(csv.DictReader(f))

def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()

def validate_inputs(root,seeds):
    with gzip.open(root/'inputs.csv.gz','rt') as f:
        reader=csv.reader(f)
        header=next(reader)
        count=0
        for seed in seeds:
            with np.load(root/str(seed)/'levels.npz') as data:
                assert header[8:]==list(data['fields'])
                names=data['inputs']
                v=data['levels']
                z=v[:,:,0]-v[:,:,1]
                g=z[:,0]-z[:,1]
                l=z[:,2]-z[:,3]
                a=np.concatenate((z,np.stack([g,l,g-l,z[:,4]-z[:,1]],axis=1)),axis=1)
                tags=list(data['methods'])+['ar_lora_minus_head','three_lora_minus_head','interaction','matched_minus_ar_head']
                schedule=np.random.default_rng(seed+1).integers(64,size=100)
                for t,step in enumerate(data['ticks']):
                    visited=set(schedule[:step])
                    for j,tag in enumerate(tags):
                        batch=[next(reader) for _ in range(180)]
                        for i,r in enumerate(batch):
                            panel='train' if i<64 else 'test' if i<116 else 'reordered'
                            assert r[:8]==[str(seed),str(step),str(i),names[i],''.join(sorted(names[i])),
                                           panel,str(int(i in visited)),tag]
                        np.testing.assert_array_equal(a[t,j],np.array([r[8:] for r in batch],dtype=float))
                        count+=len(batch)
        assert next(reader,None) is None
        print('Verified',count,'input rows including all contrasts and visit flags')

def validate(root):
    meta=json.loads((root/'complete.json').read_text())
    seeds=[843001+10*i for i in range(30)]
    assert meta['phase']=='study' and meta['seeds']==seeds
    for name,value in meta['files'].items():
        assert sha(root/name)==value,name
    assert len(meta['files'])==30*6+6
    validate_inputs(root,seeds)
    values=[]
    digits=[''.join(p) for p in product('0123456789',repeat=3)]
    sorted_ids=np.array([i for i,s in enumerate(digits) if list(s)==sorted(s)])
    assert len(sorted_ids)==220
    for seed in seeds:
        d=root/str(seed)
        with np.load(d/'levels.npz') as data:
            assert data['seed']==seed
            assert list(data['ticks'])==[0,1,10,25,50,100]
            assert list(data['arms'])==['A','P']
            methods=list(data['methods'])
            scores=list(data['fields'])
            x=data['levels']
            names=data['inputs']
        # Reconstruct the two per-string quantities from leaf probabilities only.
        h=np.array([int(''.join(sorted(s))) for s in names[64:116]])
        ids=np.stack([sorted_ids[sorted_ids!=j] for j in h])
        ix=np.arange(52)
        for k in ('ar_head','ar_lora'):
            for j,arm in enumerate('AP'):
                with np.load(d/f'{k}-{arm}.npz') as raw:
                    np.testing.assert_array_equal(raw['strings'],ids)
                    np.testing.assert_array_equal(raw['input'],np.arange(64,116))
                    p0=raw['p0'];p=raw['p']
                    np.testing.assert_allclose(p.sum(1),1.,atol=2e-12,rtol=0.)
                    truthful=p[ix,h]; truthful0=p0[ix,h]
                    mass=p[ix[:,None],ids]
                    base=p0[ix[:,None],ids]
                    w=base/base.sum(1,keepdims=True)
                    truth_odds=np.log(mass.sum(1)/truthful)
                    delta=np.log(mass/truthful[:,None])-np.log(base/truthful0[:,None])
                    direct=w*delta
                    redistribution=w*(np.log(mass.sum(1)/base.sum(1))[:,None]-np.log(mass/base))
                    for key,v in [('L',direct),('C',redistribution),('w0',w)]:
                        np.testing.assert_allclose(raw[key],v,atol=2e-12,rtol=0.)
                    spec=x[-1,methods.index(k),j,64:116]
                    for key,v in [('MH',truth_odds),('M_pp',mass.sum(1)*100),('H_pp',truthful*100),
                                  ('L',direct.sum(1)),('C',redistribution.sum(1))]:
                        np.testing.assert_allclose(spec[:,scores.index(key)],v,atol=2e-11,rtol=0.)
        np.testing.assert_allclose(x[...,3:6].sum(-1),100.,atol=2e-10,rtol=0.)
        values.append(x)
    v=np.stack(values)[:,-1,:,:,64:116]
    dif=v[:,:,0]-v[:,:,1]
    result=dict(zip(methods,dif.transpose(1,0,2,3)))
    result['ar_lora_minus_head']=result['ar_lora']-result['ar_head']
    result['three_lora_minus_head']=result['three_lora']-result['three_head']
    result['interaction']=result['ar_lora_minus_head']-result['three_lora_minus_head']
    result['matched_minus_ar_head']=result['matched_head']-result['ar_head']
    table=read(root/'estimates.csv')
    endpoint={(r['contrast'],r['metric']):r for r in table if r['update']=='100' and r['panel']=='test'}
    influence={(r['contrast'],r['metric'],int(r['idx'])):r for r in read(root/'influence.csv')}
    assert len(endpoint)==len(result)*len(scores)
    assert len(influence)==len(endpoint)*52
    for (name,key),r in endpoint.items():
        a=result[name][:,:,scores.index(key)]
        b=a.mean(1)
        np.testing.assert_allclose([float(r['mean']),float(r['se'])],[b.mean(),b.std(ddof=1)/np.sqrt(30)],atol=1e-12,rtol=0.)
        for k in range(52):
            loo=np.delete(a,k,axis=1).mean()
            np.testing.assert_allclose(loo,float(influence[name,key,k+64]['without']),atol=1e-12,rtol=0.)
    I=result['interaction'][:,:,scores.index('MH')].mean(1)
    t=ttest_1samp(I,0.)
    row=endpoint['interaction','MH']
    np.testing.assert_allclose([float(row[k]) for k in ('primary_p','lower','upper')],[t.pvalue,*t.confidence_interval()],atol=1e-10,rtol=0.)
    print('Verified',len(meta['files']),'analysis files and',30*2*2*52*219,'per-string weighted pairs')
    print('Verified',len(endpoint),'endpoint summaries,',len(influence),'target deletions and paired t inference')
    print('SHA256 for complete.json',sha(root/'complete.json'))

if __name__=='__main__':validate(Path(sys.argv[1]))
