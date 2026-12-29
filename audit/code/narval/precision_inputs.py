"""Descriptive pooled input comparison. No rescaling of the actual interventions."""
import csv,sys
from pathlib import Path
import numpy as np
from precision_summary import dump

def run(archive,out):
    with (archive/'landmarks.csv').open() as f:
        inp={(r['arm'],int(r['seed']),int(r['step'])):float(r['reference_input_F']) for r in csv.DictReader(f)}
    assert len(inp)==240
    with (out/'precision_points.csv').open() as f:
        pts=[r for r in csv.DictReader(f) if r['probe']=='reference' and r['metric']=='y']
    idx=np.random.default_rng(260124).integers(20,size=(100000,20))
    def pool(a):
        means=np.array(a).reshape(20,3).mean(1)
        return np.r_[means.mean(),means[idx].mean(1)]
    rows=[]
    for arm in 'AB':
        rec={}
        for task in ('max','copy'):
            cell=[r for r in pts if r['cell']==task+arm]
            assert [(int(r['block']),int(r['t'])) for r in cell]==[(j,t) for j in range(20) for t in (200,400,600)]
            if not all(r['fp32'] for r in cell): break
            c=pool([inp[r['cell'],137001+10*int(r['block']),int(r['t'])] for r in cell])
            assert np.all(c>0)
            response=pool([float(r['fp32']) for r in cell])
            rec[task]=(c,response,response/c)
        if len(rec)<2: continue
        a,ya,ra=rec['max']
        b,yb,rb=rec['copy']
        size=(a-b)*(ra+rb)/2
        rate=(a+b)*(ra-rb)/2
        np.testing.assert_allclose(size+rate,ya-yb,rtol=0,atol=1e-14)
        for k,v in dict(number_input=a,copy_input=b,number_rate=ra,copy_rate=rb,
                        rate_gap=ra-rb,response_gap=ya-yb,input_term=size,rate_term=rate).items():
            lo,hi=np.quantile(v[1:],[.025,.975])
            rows.append(dict(arm=arm,metric=k,mean=v[0],lo=lo,hi=hi))
    dump(out/'reference_inputs.csv',rows)
if __name__=='__main__': run(*map(Path,sys.argv[1:]))
