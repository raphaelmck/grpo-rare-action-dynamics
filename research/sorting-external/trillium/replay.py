"""Known two-pair CPU outcomes only. Do not mix with the Trillium series."""
import csv
from pathlib import Path
import numpy as np
from collect import block
from paired import KINDS,FIELDS,TEST,CONTRASTS,contrast
from inference import export,save

def run(out):
    out.mkdir(exist_ok=False)
    features={k:Path('private/smoke')/k for k in KINDS}
    seeds=(816001,816011)
    series=[]
    old=list(csv.DictReader(open('../results/live.csv')))
    for seed in seeds:
        paths={k:Path('../private')/(tag+str(seed)) for k,tag in zip(KINDS,('live','choice'))}
        data=block(paths,seed,out/str(seed),ticks=(0,100),features=features)
        series.append(data)
        for k,pos in zip(KINDS,[0,2]):
            mean=contrast(data[-1])[pos,TEST].mean(0)
            for i,metric in enumerate(FIELDS[:6]):
                row,=[r for r in old if r['kind']==paths[k].name and r['metric']==dict(L='fixed',C='mix').get(metric,metric) and r['t']=='100' and r['panel']=='test']
                np.testing.assert_allclose(mean[i],float(row['delta']),rtol=0.,atol=1e-12)
    d=export(np.stack(series),seeds,(0,100),out)
    rows=[]
    for j,k in enumerate(CONTRASTS):
        for i,m in enumerate(FIELDS):
            x=d[:,1,j,:,i][:,TEST]
            y=x.mean(1)
            mean=y.mean()
            loo=(52*mean-x.mean(0))/51
            rows.append(dict(contrast=k,metric=m,first=y[0],second=y[1],mean=mean,
                  descriptive_se=y.std(ddof=1)/np.sqrt(2),delete_min=loo.min(),delete_max=loo.max()))
    save(out/'historical.csv',rows)
if __name__=='__main__':run(Path('private/replay'))
