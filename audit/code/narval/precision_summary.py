"""Paired precision diagnostics, with optional complete GPU replay cells. Never edit scores."""
from pathlib import Path
import argparse, csv, gzip, json, tarfile
import numpy as np
from preserve_measure import digest,DIGEST
from precision_replay import PAIRS

def dump(file,rows):
    with file.open('w') as f:
        writer=csv.DictWriter(f,fieldnames=rows[0],lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)

def summarize(source,out,replay=None):
    assert digest(source)==DIGEST
    out.mkdir(exist_ok=True,parents=True)
    data=[]
    with tarfile.open(source) as tar:
        for i in range(80):
            cell=('maxA','maxB','copyA','copyB')[i%4]
            alt={}
            if replay and (replay/str(i)/'fixed.json.gz').exists():
                result=json.loads(gzip.decompress((replay/str(i)/'fixed.json.gz').read_bytes()))
                assert result['index']==i
                alt={r['t']:r['contrasts'] for r in result['rows']}
                assert set(alt)=={200,400,600}
            for t in (200,400,600):
                z=json.loads(gzip.decompress(tar.extractfile(f'results/{i}/probe-{t}.json.gz').read()))
                for key,(a,b) in PAIRS.items():
                    ra,rb=[z['branches'][k] for k in (a,b)]
                    d=z['contrasts'][key]
                    for j,label in enumerate(('y','m'),1):
                        l=6+j
                        r=dict(index=i,block=i//4,cell=cell,t=t,probe=key,metric=label,
                            full=d['value'][l],four=ra['chunk4'][j]-rb['chunk4'][j],
                            projected=d['actual_proj'][l],shadow=d['direct'][l],
                            reconstructed=d['direct'][l]+(ra['recon_proj_err'][l]-rb['recon_proj_err'][l]))
                        if alt:
                            p=alt[t][key]
                            assert r['full']==p['full'][l] and r['four']==p['chunk'][j] and r['projected']==p['bf_grad'][l]
                            r.update(fp32=p['fp32'][l],fp_grad=p['fp32_grad'][j-1],twice_half=2*p['half'][j],
                                fp_local=p['fp32'][j],fp_train=p['fp32'][j+3])
                        data.append(r)
    if replay:
        for r in data:
            for k in ('fp32','fp_grad','twice_half','fp_local','fp_train'): r.setdefault(k,None)
    dump(out/'precision_points.csv',data)
    rng=np.random.default_rng(260124)
    idx=rng.integers(20,size=(100000,20))
    def summary(v):
        assert v.shape==(20,3)
        means=v.mean(1)
        low,high=np.quantile(means[idx].mean(1),[.025,.975])
        return dict(mean=means.mean(),lo=low,hi=high,se=means.std(ddof=1)/np.sqrt(20))
    effects,errors,ratios=[],[],[]
    for key in PAIRS:
        for label in ('y','m'):
            for arm in 'AB':
                values={}
                for task in ('max','copy'):
                    rows=[r for r in data if r['cell']==task+arm and r['probe']==key and r['metric']==label]
                    values[task]={k:np.array([r[k] for r in rows]).reshape(20,3) for k in list(rows[0])[6:]
                                  if all(r.get(k)!=None for r in rows)}
                if all('fp32' in v for v in values.values()):
                    def means(v):
                        blocks=v.mean(1)
                        return np.r_[blocks.mean(),blocks[idx].mean(1)]
                    def describe(v):
                        return [float(v[0]),*np.quantile(v[1:][np.isfinite(v[1:])],[.025,.975])]
                    def ratio(a,b):
                        return np.divide(a,b,where=b!=0,out=np.full_like(a,np.nan))
                    rc={}
                    for task,v in values.items():
                        num,den=means(v['fp32']),means(v['fp_local'])
                        rc[task]=ratio(num,den)
                        meta=dict(probe=key,metric=label,arm=arm,task=task)
                        item=dict(numerator=num,denominator=den,transfer=rc[task])
                        ratios.append(dict(**meta,**{k+'_'+col:f for k,x in item.items()
                                  for col,f in zip(('mean','lo','hi'),describe(x))},
                                  nonpositive_den=int((den[1:]<=0).sum()),zero_den=int((den[1:]==0).sum())))
                    for tag,num,den in [('transfer_copy_over_number',rc['copy'],rc['max']),
                                        ('absolute_copy_over_number',means(values['copy']['fp32']),means(values['max']['fp32']))]:
                        item=dict(numerator=num,denominator=den,transfer=ratio(num,den))
                        ratios.append(dict(probe=key,metric=label,arm=arm,task=tag,
                                    **{k+'_'+col:f for k,x in item.items()
                                  for col,f in zip(('mean','lo','hi'),describe(x))},
                                  nonpositive_den=int((den[1:]<=0).sum()),zero_den=int((den[1:]==0).sum())))
                values['max-copy']={k:v-values['copy'][k] for k,v in values['max'].items() if k in values['copy']}
                for task,v in values.items():
                    meta=dict(probe=key,metric=label,arm=arm,task=task)
                    for k,x in v.items(): effects.append(dict(**meta,method=k,**summary(x)))
                    for a,b in [('full','four'),('full','projected'),('four','projected'),
                                ('projected','shadow'),('reconstructed','shadow'),('full','fp32'),
                                ('four','fp32'),('projected','fp_grad'),('fp32','fp_grad'),('fp32','twice_half')]:
                        if b not in v: continue
                        delta=v[a]-v[b]
                        errors.append(dict(**meta,pair=a+'-'+b,**summary(delta),
                            flips=int((v[a]*v[b]<0).sum()),mae=abs(delta).mean(),rmse=np.sqrt((delta**2).mean()),
                            max_abs=abs(delta).max()))
    if ratios: dump(out/'precision_ratios.csv',ratios)
    dump(out/'precision_means.csv',effects)
    dump(out/'precision_errors.csv',errors)

if __name__=='__main__':
    a=argparse.ArgumentParser()
    a.add_argument('source',type=Path)
    a.add_argument('out',type=Path)
    a.add_argument('--replay',type=Path)
    summarize(**vars(a.parse_args()))
