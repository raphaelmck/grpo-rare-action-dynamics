"""Illustrative future designs, separate from the frozen exploratory inference.
Resample whole centered blocks and add imposed shifts of both signs. Scale
centered residuals so the empirical resampling law has the pilot sample SD.
"""
from pathlib import Path
import math,csv
import numpy as np
from scipy.stats import t

def simulate(residual,n,shift,rng,reps=50000):
    m=len(residual)
    count=rng.multinomial(n,np.full(m,1/m),size=reps)
    mu=(count@residual)/n
    se=np.sqrt(np.maximum(count@(residual**2)-n*mu**2,0.)/(n*(n-1)))
    half=t.ppf(.975,n-1)*se
    return dict(coverage=np.mean(abs(mu)<=half),
                power_positive=np.mean(abs(mu+shift)>half),
                power_negative=np.mean(abs(mu-shift)>half))

def forecast(path):
    with (path/'streams.csv').open() as f:
        rows=[r for r in csv.DictReader(f) if r['panel']=='test' and r['update']=='100']
    forecasts=[]
    rng=np.random.default_rng(864002)
    for name,key,shifts in [('interaction','MH',[.025,.05,.1]),
                            ('ar_lora','L',[.01,.02]),('ar_lora','C',[.01,.02]),
                            ('ar_lora','MH',[.01,.02]),('ar_lora','M_pp',[.05,.1])]:
        v=np.array([float(r[key]) for r in rows if r['contrast']==name])
        assert v.shape==(30,)
        residual=(v-v.mean())*math.sqrt(30/29)
        sd=v.std(ddof=1)
        for delta in shifts:
            plan=math.ceil((3.242*sd/delta)**2)
            for n in sorted({30,max(plan,3),max(30,math.ceil(plan*1.15))}):
                forecasts.append(dict(contrast=name,metric=key,delta=delta,sd=sd,normal_plan=plan,n=n,
                    **simulate(residual,n,delta,rng)))
    with (path/'planning.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=forecasts[0])
        w.writeheader()
        w.writerows(forecasts)
if __name__=='__main__':forecast(Path('results'))
