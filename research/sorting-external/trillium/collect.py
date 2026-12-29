"""Validate complete runs before paired inference. No partial scientific summaries."""
import argparse, csv, gzip, hashlib, json
from pathlib import Path
import numpy as np
from paired import (KINDS,SPECS,FIELDS,TEST,TICKS,SEEDS,CONTRASTS,labels,schedule,
                    fit,probabilities,readout,matched_logits,check_trace,contrast)
from panels import digits, choice
from tree import aggregate

def digest(f):
    return hashlib.sha256(f.read_bytes()).hexdigest()

def verify(root,phase,index,kind,seed,steps):
    d=root/phase if phase=='smoke' else root/phase/str(index)
    data=d/kind
    files={p.relative_to(d).as_posix() for p in data.iterdir()}
    listed={}
    for line in (d/'outputs.sha256').read_text().splitlines():
        h,f=line.split()
        if f.startswith(kind+'/'):listed[f]=h
    assert files==set(listed) and files
    for f,h in listed.items():
        assert digest(d/f)==h
    receipt=json.loads((data/'receipt.json').read_text())
    for k,value in dict(seed=seed,format=kind,steps=steps,panel=digits()).items():
        assert receipt[k]==value,k
    assert receipt['A']!=receipt['P']
    if phase=='smoke':
        assert receipt['device']=='cpu'
    else:
        assert receipt['device']=='cuda' and 'H100' in receipt['hardware']
        assert receipt['source']==digest(Path(__file__).with_name('sources.sha256'))
        assert receipt['array']==(root/phase/'jobid').read_text().strip()
        assert receipt['task']==str(index)
    assert len(receipt['serial'])==(6 if kind=='ar' else 3)
    assert max(receipt['serial']) < (.005 if phase=='smoke' else 1.)
    for arm in 'AP':
        assert (data/(arm+'.pt')).stat().st_size>1605632*4
    return data,receipt

def block(paths,seed,out,ticks=TICKS,features=None):
    """features is only for the two historical CPU replay fixtures."""
    out.mkdir()
    steps=ticks[-1]
    result=np.empty((len(ticks),len(SPECS),2,180,len(FIELDS)))
    starts={}
    weights={}
    for idx,kind in enumerate(('ar','three','matched')):
        k='three' if kind=='matched' else kind
        source=paths[k]
        feature_path=features[k] if features else source
        x=np.load(feature_path/'x.npy')
        z0=np.load(source/'baseline.npy')
        if features:
            np.testing.assert_equal(z0,np.load(feature_path/'baseline.npy'))
        if kind=='matched':
            z0=matched_logits(starts['ar'])
        starts[kind]=z0
        r=labels(k)
        p0=probabilities(z0)
        trace,draws=fit(x,z0,r,seed,steps)
        weights[kind]=np.stack([trace[t] for t in ticks])
        weights[kind+'_draws']=draws
        if not features and kind!='matched':
            first=check_trace(source,seed,k,z0,steps)
            np.testing.assert_equal(first,draws[0,0])
        for it,t in enumerate(ticks):
            for ia,arm in enumerate('AP'):
                policies={'head':probabilities(z0+x@trace[t][ia])}
                if kind!='matched':
                    if t==0:
                        policies['lora']=p0
                    else:
                        with np.load(source/f'{arm}{t}.npz') as saved:
                            np.testing.assert_equal(saved['idx'],np.arange(180))
                            policies['lora']=probabilities(saved['z'])
                            np.testing.assert_allclose(aggregate(policies['lora'],r),saved['hfm'],atol=1e-12,rtol=0.)
                for method,p in policies.items():
                    name=kind+'_'+method
                    vals,(w0,L,C)=readout(p0,p,r)
                    result[it,SPECS.index(name),ia]=vals
                    if t==steps and kind=='ar':
                        ids=np.nonzero(r[TEST]==2)[1].reshape(len(TEST),219)
                        np.savez_compressed(out/f'{name}-{arm}.npz',input=TEST,strings=ids,
                            w0=w0[TEST],L=L[TEST],C=C[TEST],p=p[TEST],p0=p0[TEST])
    np.testing.assert_allclose(contrast(result[0]),0,atol=1e-12)
    assert np.isfinite(result).all()
    np.savez_compressed(out/'heads.npz',**weights)
    np.savez_compressed(out/'levels.npz',seed=seed,ticks=ticks,methods=SPECS,fields=FIELDS,
                        arms=['A','P'],inputs=digits(),levels=result)
    return result

def gather(root,phase,out):
    assert __debug__
    out.mkdir(mode=0o700,parents=True,exist_ok=False)
    steps=2 if phase=='smoke' else 100
    ticks=(0,2) if phase=='smoke' else TICKS
    seeds=SEEDS if phase=='study' else (841001 if phase=='smoke' else 842001,)
    records=[]
    identities=set()
    for j,seed in enumerate(seeds):
        paths={}
        receipts=[]
        for i,k in enumerate(KINDS):
            ix=2*j+i if phase=='study' else 0
            paths[k],receipt=verify(root,phase,ix,k,seed,steps)
            receipts.append(receipt)
        for key in ('init','numpy','torch','transformers'):
            assert receipts[0][key]==receipts[1][key]
        assert receipts[0]['init'] not in identities
        identities.add(receipts[0]['init'])
        if phase=='smoke':
            for k in KINDS:
                for arm in 'AP':
                    with np.load(paths[k]/f'{arm}1.npz') as f:
                        np.testing.assert_equal(f['idx'],[0,1,2,3,64,65,66,67])
                        np.testing.assert_allclose(aggregate(probabilities(f['z']),labels(k)[f['idx']]),f['hfm'],atol=1e-12)
        records.append(block(paths,seed,out/str(seed),ticks))
    if phase=='study':
        from inference import analyze
        analyze(np.stack(records),seeds,ticks,out)
    (out/'complete.json').write_text(json.dumps(dict(phase=phase,seeds=seeds,ticks=ticks,
        files={str(f.relative_to(out)):digest(f) for f in sorted(out.rglob('*')) if f.is_file()}),indent=2))
    print(phase,'validated blocks',len(seeds))

if __name__=='__main__':
    a=argparse.ArgumentParser()
    a.add_argument('root',type=Path)
    a.add_argument('phase',choices=['pilot','study','smoke'])
    a.add_argument('out',type=Path)
    gather(**vars(a.parse_args()))
