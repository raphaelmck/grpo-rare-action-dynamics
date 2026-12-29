"""One row per stream, target and estimand. Tests use whole-stream variation only."""
import csv, gzip, math
from pathlib import Path
import numpy as np
from paired import FIELDS,SPECS,CONTRASTS,TEST,TICKS,SEEDS,contrast,schedule
from panels import digits

def save(path,rows):
    with path.open('x',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)

def pvalue29(t):
    # For 29 df, two-sided survival is the regularized beta integral
    # after substitution u=sin(theta)^2. Evaluate by Gauss-Legendre.
    theta=math.atan2(math.sqrt(29),abs(t))
    x,w=np.polynomial.legendre.leggauss(40)
    def integral(a):
        return a/2*(w@np.sin((x+1)*(a/2))**28)
    return min(1.,integral(theta)/integral(math.pi/2))

def estimates(y,boot):
    assert y.shape[0]==30 and np.isfinite(y).all()
    mu=y.mean()
    sd=y.std(ddof=1)
    se=sd/math.sqrt(30)
    half=2.045229642132703*se
    low,high=np.quantile(boot@y,[.025,.975])
    return dict(mean=mu,sd=sd,se=se,halfwidth=half,lower=mu-half,upper=mu+half,
        bootstrap_lower=low,bootstrap_upper=high,positive=int(sum(y>0)),ties=int(sum(y==0)),
        approx_90pct_detectable=3.242*se)

def export(y,seeds,ticks,out):
    d=contrast(y)
    names=digits()
    with gzip.open(out/'inputs.csv.gz','xt',newline='') as f:
        wr=csv.writer(f)
        wr.writerow(['seed','update','idx','input','target','panel','visited','contrast',*FIELDS])
        for j,s in enumerate(seeds):
            order,_=schedule(s,ticks[-1])
            for i,t in enumerate(ticks):
                visited=set(order[:t])
                for k,tag in enumerate(CONTRASTS):
                    for h,x in enumerate(names):
                        panel='train' if h<64 else 'test' if h<116 else 'reordered'
                        wr.writerow([s,t,h,x,''.join(sorted(x)),panel,int(h in visited),tag,*d[j,i,k,h]])
    return d

def analyze(y,seeds,ticks,out):
    assert tuple(seeds)==SEEDS and tuple(ticks)==TICKS
    assert y.shape==(30,6,5,2,180,8) and np.isfinite(y).all()
    d=export(y,seeds,ticks,out)
    boot=np.random.default_rng(864001).multinomial(30,np.full(30,1/30),size=20000)/30
    rows=[]; levels=[]; streams=[]; influence=[]
    xs=digits()
    for i,t in enumerate(ticks):
        for panel,idx in [('train',np.arange(64)),('test',TEST),('reordered',np.arange(116,180)),('visited',None)]:
            if idx is None and not t:continue
            if idx is None:
                pooled=np.stack([a[...,np.unique(schedule(s)[0][:t]),:].mean(-2) for a,s in zip(y[:,i],seeds)])
            else:
                pooled=np.take(y[:,i],idx,axis=-2).mean(-2)
            v=contrast(pooled[...,None,:])[...,0,:]
            for k,name in enumerate(SPECS):
                for a,arm in enumerate('AP'):
                    levels.append(dict(update=t,panel=panel,procedure=name,reference=arm,
                                       **dict(zip(FIELDS,pooled[:,k,a].mean(0)))))
            for k,tag in enumerate(CONTRASTS):
                keys=dict(update=t,panel=panel,contrast=tag)
                for s,val in zip(seeds,v[:,k]):
                    streams.append(dict(**keys,seed=s,**dict(zip(FIELDS,val))))
                for h,metric in enumerate(FIELDS):
                    vals=v[:,k,h]
                    rec=estimates(vals,boot)
                    primary=t==100 and panel=='test' and tag=='interaction' and metric=='MH'
                    p=pvalue29(rec['mean']/rec['se']) if primary and rec['se'] else ''
                    rows.append(dict(**keys,metric=metric,**rec,primary_p=p))
                    if t!=100 or panel!='test':continue
                    a=d[:,i,k,:,h][:,TEST]
                    np.testing.assert_allclose(a.mean(1),vals,atol=2e-12,rtol=0.)
                    loo=(52*vals[:,None]-a)/51
                    avg=a.mean(0)
                    half=a.std(0,ddof=1)*(2.045229642132703/math.sqrt(30))
                    half_loo=loo.std(0,ddof=1)*(2.045229642132703/math.sqrt(30))
                    for j,num in enumerate(TEST):
                        influence.append(dict(**keys,metric=metric,idx=num,input=xs[num],
                            target=''.join(sorted(xs[num])),mean=avg[j],halfwidth=half[j],
                            without=loo[:,j].mean(),without_halfwidth=half_loo[j],
                            deletion_change=loo[:,j].mean()-rec['mean']))
    save(out/'estimates.csv',rows)
    save(out/'levels.csv',levels)
    save(out/'streams.csv',streams)
    save(out/'influence.csv',influence)
    primary,=[v for v in rows if v['primary_p']!=''] or [None]
    report(rows,influence,primary,out)

def report(rows,influence,primary,out):
    final={(v['contrast'],v['metric']):v for v in rows if v['panel']=='test' and v['update']==100}
    lines=['# Exploratory Trillium results at 100 updates','',
        '[num] 30 whole paired streams on 52 fixed unseen inputs. A minus P. Intervals are pointwise 95% Student intervals. M is in percentage points.','',
        '| Procedure or contrast | Δ log(M/H) | Δ initial-weight term | Δ conditional KL | Δ M |',
        '|---|---:|---:|---:|---:|']
    for name in CONTRASTS:
        values=[]
        for m in ['MH','L','C','M_pp']:
            r=final[name,m]
            values.append(f"{r['mean']:+.5f} [{r['lower']:+.5f}, {r['upper']:+.5f}]")
        lines.append('| '+name.replace('_',' ')+' | '+' | '.join(values)+' |')
    lines+=['','## Precision and interpretation','']
    for tag,m in [('ar_lora','L'),('ar_lora','C'),('ar_lora','MH'),('ar_lora','M_pp'),('interaction','MH')]:
        v=final[tag,m]
        loo=[a['without'] for a in influence if a['metric']==m and a['contrast']==tag]
        lines.append(f"- {tag} {m} has SD {v['sd']:.5f}, SE {v['se']:.5f}, interval half-width {v['halfwidth']:.5f}, approximate 90% detectable size {v['approx_90pct_detectable']:.5f} and leave-one-target means from {min(loo):+.5f} to {max(loo):+.5f}.")
    if primary:
        lines+=['',f"Two-sided paired t test of the log interaction gives p = {primary['primary_p']:.6g}."]
    a=final['ar_lora','L']; b=final['ar_lora','C']; c=final['ar_lora','MH']
    supported=a['lower']>0 and b['upper']<0 and c['upper']<0
    lines+=['', 'The intervals support the full directional pattern.' if supported else
        'The full frozen-head directional pattern is unresolved or contradicted. Inspect the three component signs and intervals separately.',
        'An accounting result alone cannot establish causal mediation. New streams and an independently chosen meaningful effect are required for confirmation.']
    if b['upper']<0:
        lines.append('Redistribution contributes in the reversal direction.')
    if a['upper']<0:
        lines.append('The initial-weight component is also negative. This contradicts the positive component of the earlier head pattern.')
    if c['upper']<0 and final['ar_lora','M_pp']['upper']<0:
        lines.append('Both aggregate odds and accepted-error incidence favored fewer errors under A.')
    elif c['lower']>0 and final['ar_lora','M_pp']['lower']>0:
        lines.append('Both aggregate odds and accepted-error incidence favored more errors under A.')
    else:
        lines.append('Both scales do not jointly establish a direction for incidence.')
    uncertain=any(v['lower']<=0<=v['upper'] for v in (a,b,c,final['interaction','MH']))
    lines.append('A further powered study is warranted to resolve intervals spanning zero before extrapolation.' if uncertain else
                 'The directional estimates are resolved on this panel. A broader claim still needs an independent powered confirmation.')
    lines.append('For a prespecified meaningful difference δ, a first planning estimate is ceil((3.242 SD / δ)²) new matched blocks. No δ was set in this pilot.')
    (out/'REPORT.md').write_text('\n'.join(lines)+'\n')
