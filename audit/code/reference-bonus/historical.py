"""On the host holding display.npz, print aggregate design inputs only."""
from pathlib import Path
import sys
import numpy as np

with np.load(Path(sys.argv[1]),allow_pickle=False) as f:
    assert f['metrics'][0]=='MH' and f['time'][300]==300
    for t in (120,300,600):
        a,b=f['A'][:,t,0],f['B'][:,t,0]
        d=a-b
        print(t,'paired mean, SD, median, positive, skew, corr',d.mean(),d.std(ddof=1),
              np.median(d),(d>0).sum(),np.mean(((d-d.mean())/d.std())**3),np.corrcoef(a,b)[0,1])
if len(sys.argv)>2:
    import json
    records=[json.loads((Path(sys.argv[2])/f"{i}.json").read_text()) for i in range(90)]
    for k in ('core_seconds','diagnostic_seconds','seconds'):
        a=np.array([v[k] for v in records])
        if k=='core_seconds':
            a/=np.tile([4800,4800,2400],30)
        elif k=='diagnostic_seconds':
            a/=np.tile([6,6,4],30)
        else:
            a-=[v['core_seconds']+v['diagnostic_seconds'] for v in records]
        print(k,np.percentile(a,[10,50,90,100]))
