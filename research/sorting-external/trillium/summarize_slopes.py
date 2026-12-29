"""Average exact initial CPU directional derivatives by adapter initialization."""
import numpy as np
from pathlib import Path
import csv,json
from scipy.stats import t
root=Path('results')
rows=[]
targets=[]
names=json.loads(Path("inventory.json").read_text())["digits"]
for k in ('ar','three'):
    with (root/('slopes-'+k+'.csv')).open() as f:
        grid={(r['panel'],r['metric'],int(r['idx']),int(r['seed'])):float(r['slope']) for r in csv.DictReader(f)}
    assert len(grid)==30*(64+52*2)
    for panel,key in [('self','MH'),('test','MH'),('test','M')]:
        ids=range(64) if panel=='self' else range(64,116)
        x=np.array([[grid[panel,key,i,843001+10*j] for i in ids] for j in range(30)])
        y=x.mean(1)
        if panel=='test':
            for j,i in enumerate(ids):
                loo=np.delete(x,j,axis=1).mean(1)
                targets.append(dict(format=k,metric=key,idx=i,display=names[i],target=''.join(sorted(names[i])),
                    mean=x[:,j].mean(),without=loo.mean(),without_halfwidth=t.ppf(.975,29)*loo.std(ddof=1)/np.sqrt(30)))
        hw=t.ppf(.975,29)*y.std(ddof=1)/np.sqrt(30)
        rows.append(dict(format=k,panel=panel,metric=key,mean=y.mean(),lower=y.mean()-hw,upper=y.mean()+hw,
                         positive_seeds=(y>0).sum(),positive_inputs=(x.mean(0)>0).sum(),inputs=len(ids)))
with (root/'initial.csv').open('w',newline='') as f:
    w=csv.DictWriter(f,fieldnames=rows[0])
    w.writeheader()
    w.writerows(rows)

with (root/'initial-targets.csv').open('w',newline='') as f:
    w=csv.DictWriter(f,fieldnames=targets[0])
    w.writeheader()
    w.writerows(targets)
