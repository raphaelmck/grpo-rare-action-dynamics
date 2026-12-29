from summarize import save,metrics,names,D
from head import data
import numpy as np
from pathlib import Path
import csv
rows=[]
live=list(csv.DictReader(open('results/live.csv')))
for kind,key in [('ar','live'),('three','choice')]:
    x,z,r,n,end=data(kind)
    with np.load(D/f'main{kind}.npz') as h:
        for i,seed in enumerate([816001,816011]):
            assert h['seeds'][i]==seed
            root=D/f'{key}{seed}'
            z0=np.load(root/'baseline.npy')
            err=abs(z0-z).max()
            assert err<.00005
            for j,arm in enumerate('AP'):
                with np.load(root/(arm+'.npz')) as file:
                    np.testing.assert_equal(file['order'],h['order'][i,:100])
                    np.testing.assert_equal(file['leaf'][0],h['draws'][0,2*i+j])
            for t in (0,1,10,25,50,100):
                level=h['reads'][list(h['ticks']).index(t),i]
                for panel,sl in [('train',slice(64)),('test',slice(64,116)),('reordered',slice(116,None))]:
                    if t not in (0,100):
                        if panel=='reordered':continue
                        sl=slice(4) if panel=='train' else slice(64,68)
                    a,p=metrics(level[:,sl]).mean(1)
                    for name,v in zip(names,a-p):
                        item,=[row for row in live if row['kind']==root.name and int(row['t'])==t and row['metric']==name and row['panel']==panel]
                        assert int(item['n'])==level[:,sl].shape[1]
                        rows.append(dict(kind=kind,seed=seed,t=t,panel=panel,n=item['n'],metric=name,head=v,lora=float(item['delta']),diff=float(item['delta'])-v,initial_logit_err=err))
save('matched-pilots.csv',rows)
