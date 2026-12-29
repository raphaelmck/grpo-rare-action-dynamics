"""Log of arithmetic mean M across prompts and streams versus mean log odds."""
from summarize import D,save
import numpy as np
rows=[]
for label,ids in [(k,[f'rep{j}{k}' for j in range(8)]) for k in ('ar','matched','three','five')]+[(k,[k+str(j) for j in range(2 if 'flat' in k else 4)]) for k in ('free','tied','arith','freeflat','tiedflat','arithflat')]:
    p=[]
    for f in ids:
        with np.load(D/(f+'.npz')) as file:
            sl=slice(256,384) if label=='five' else slice(64,116)
            ticks=file['ticks']
            p.append(file['reads'][:,:,:,sl,:])
    for t,arr in zip(ticks,np.concatenate(p,axis=1)):
        h,_,m=np.moveaxis(arr,-1,0)
        lm=np.log(m)
        totals=np.log(m.mean((0,2)))
        logh=np.log(h).mean((0,2))
        odds=lm.mean((0,2))-logh
        within=np.log(m.mean(0)).mean(1)-lm.mean((0,2))
        between=totals-np.log(m.mean(0)).mean(1)
        np.testing.assert_allclose(odds+logh+within+between,totals,atol=1e-12)
        agg=lambda a:a[0]-a[1]
        d=m[:,0].mean(0)-m[:,1].mean(0)
        loo=100*(d.sum()-d)/(len(d)-1)
        rows.append(dict(kind=label,t=t,odds=agg(odds),logH=agg(logh),seed_gap=agg(within),
                         prompt_gap=agg(between),log_mean_M=agg(totals),M_pp=100*d.mean(),
                         positive_targets=sum(d>0),n=len(d),loo_min=loo.min(),loo_max=loo.max()))
save('scales.csv',rows)
