"""Analyze the frozen paths. No simulation, manuscript or experimental writes."""
from collections import defaultdict
import csv,math
from pathlib import Path
import numpy as np
from scipy.integrate import solve_ivp
from scipy.special import beta as beta_fn
from scipy.stats import ks_2samp
from rarity_design import cells,root
from flow import run,asym,means

b=.06807
alpha,beta=means(np.array([1.,0.,0.]))*[-1,1]
nboot=5000
def read(p):
    with open(p) as f:return list(csv.DictReader(f))
def save(name,rows):
    with (root/name).open('w') as f:
        w=csv.DictWriter(f,fieldnames=rows[0].keys(),lineterminator='\n')
        w.writeheader();w.writerows(rows)
def sharp(l,K=0):
    # THEORY 4, valid here with A=C=2.
    r=2-2*l
    gamma=2/r
    if not K:
        return (1-b)/beta*(b*alpha/beta)**(gamma-1)*beta_fn(2/r,gamma)/r
    def ode(v,u):
        S=max(u[0],0)
        return [r*b/beta*(alpha*np.exp(-r*v)-K*(1-b)*S**gamma*np.exp(-2*v)),
                (1-b)/beta*S**(gamma-1)*np.exp(-2*v)]
    sol=solve_ivp(ode,[0,40],[0.,0.],rtol=1e-11,atol=1e-14)
    assert sol.success
    return sol.y[1,-1]
def target(c):
    l,k,r=c['lam'],c['k'],c['rho']
    if not k:return sharp(l)*r**(-1/(1-l))
    if c['series']=='pos':return asym(b,k,2*l-1)[-1]/r
    if c['series'].startswith('K'):return sharp(l,k/r**2)/r**2
    if c['series']=='weak':return math.sqrt(alpha*(1-b))/(1.5*beta*r*math.sqrt(k))
    raise ValueError(c)
def band(x):return np.percentile(x,[2.5,97.5])
def fmt(m,x):
    a,d=band(x)
    return '%.4g [%.4g,%.4g]'%(m,a,d)
def inputs():
    data=np.loadtxt(root/'rarity_draws.txt',skiprows=1,dtype=np.int64)
    assert len(data)==sum(c['n'] for c in cells)
    saved=read(root/'rarity_cells.csv')
    assert saved==[{k:str(v) for k,v in c.items()} for c in cells]
    assert np.all(data[:,4]==1),'Censoring present. No uncensored slope analysis.'
    assert np.all(data[:,3]-data[:,2]>=19)
    print('cells, confirmed, max step, max adaptive step',len(cells),len(data),data[:,3].max(),
          max(data[data[:,0]==c['id'],3].max() for c in cells if c['mode']>=2))
    print('times >20 million in matched decreasing AdamW zero last:',
          sum(data[data[:,0]==187,3]>20_000_000))
    return data
def stats():
    draws=inputs()
    np.testing.assert_allclose(sharp(.5),(1-b)*b*alpha/(6*beta**2),rtol=1e-12)
    np.testing.assert_allclose(math.sqrt(alpha*(1-b))/(1.5*beta),.40945,rtol=2e-5)
    curves=read(root/'../../manuscript/cpu_curves.csv')
    flow={(float(d['rho_or_z']),float(d['kappa_or_s'])):float(d['time_or_scaled_limit'])
          for d in curves if d['panel']=='scale'}
    # Fill just the two missing endpoints for a finite-rarity comparison.
    for k in (0.,.1):flow[.01,k]=run(b,.01,k)[0]
    groups=defaultdict(list)
    rows=[];slopes=[]
    for c in cells:
        i=c['id']; r=c['rho'];l=c['lam'];label=c['series']
        sample=draws[draws[:,0]==i]
        assert np.array_equal(sample[:,1],np.arange(c['n']))
        x=sample[:,3]*c['eta']; med=np.median(x)
        # Shared stream implies same index matrix for the paired adaptive cells.
        rng=np.random.default_rng(390000+c['stream'])
        boots=np.median(x[rng.integers(len(x),size=(nboot,len(x)))],axis=1)
        p,q=band(boots)
        T=target(c) if label in ['zero','pos','weak'] or label.startswith('K') else None
        F=flow[r,c['k']] if label in ['zero','pos'] and l==.5 else None
        a,d=np.percentile(x,[25,75])
        row=dict(id=i,series=label,lam=l,rho=r,k=c['k'],n=len(x),eta=c['eta'],eta_log=c['eta']*math.log(1/r),
                 median=med,lo=p,hi=q,q25=a,q75=d,iqr_over_med=(d-a)/med,
                 median_updates=np.median(sample[:,3]),first_median=np.median(sample[:,2])*c['eta'],
                 resets=int(sum(sample[:,3]-sample[:,2]>19)),target=T,med_over_target=med/T if T else None,
                 before_half=sum(x<=.5*T) if T else None,by_twice=sum(x<=2*T) if T else None,
                 flow=F,med_over_flow=med/F if F else None)
        rows.append(row)
        groups[label,l].append((row,boots))
    save('rarity_summary.csv',rows)
    for (name,l),group in groups.items():
        if len(group)<2:continue
        obs=np.log2([r['median'] for r,h in group])
        reps=np.log2([h for r,h in group])
        first=np.log2([r['first_median'] for r,h in group])
        n=len(group)
        windows=[('local',i,i+2) for i in range(n-1)]
        if n>=7:windows+=[('all',0,n),('common',0,7),('early',0,4),('matched_tail',3,7),('tail',n-4,n),('last3',n-3,n)]
        parts=[]
        for kind,u,v in windows:
            coord=np.log2([1/r['rho'] for r,_ in group[u:v]])
            w=coord-coord.mean();w/=w@w
            point=w@obs[u:v];boot=w@reps[u:v];lo,hi=band(boot)
            slopes.append(dict(series=name,lam=l,window=kind,rho_high=group[u][0]['rho'],rho_low=group[v-1][0]['rho'],
                levels=v-u,slope=point,lo=lo,hi=hi,first_slope=w@first[u:v]))
            if kind in ['early','tail','all']:parts.append(fmt(point,boot))
        if n>=7:print(name,round(l,4),'all / early / tail',*parts)
    save('rarity_slopes.csv',slopes)
    for l in [1/3,.5,.625]:
        for label in ('zero','pos','weak'):
            if not (label,l) in groups:continue
            print('series',label,l,'rho, median/target, IQR/median, n below half and after twice')
            for d,_ in groups[label,l]:
                print(' %.8g %.5f %.4f %d %d'%(d['rho'],d['med_over_target'],d['iqr_over_med'],
                                              d['before_half'],d['n']-d['by_twice']))
    for label in ['zero','K2','K3','K4','K5']:
        print('K',label)
        for d,h in groups[label,.5]:
            if d['rho'] in [.000625,.0003125]:
                print(' %.8g %.9g'%(d['rho'],d['target']*d['rho']**2),fmt(d['median']*d['rho']**2,h*d['rho']**2))
    for k in ('z','p'):
        a,d=[draws[draws[:,0]==groups['check'+str(m)+k,.5][0][0]['id'],3] for m in [0,1]]
        test=ks_2samp(a,d,method='asymp')
        print('direct check',k,'medians (fast,direct), KS distance',np.median(a),np.median(d),test.statistic)
        assert test.statistic<.075
    print('independent logit sharp zero, positive, weak',sharp(.5),asym(b,.1)[-1], math.sqrt(alpha*(1-b))/(1.5*beta))
    print('Adam correct displacement lower bound',.09/(.09+1e-8)+(.9/1.9)*.09/(.09*np.sqrt(.999/1.999)+1e-8))
    # Historical sweep is a separate four-seed illustration. No censored regression.
    old=read(root/'../../audit/results/narval-sweep1/seeds.csv')
    for k in [0.,.1]:
        hist=[];bench=[]
        for r in [.02,.01,.005]:
            t=run(b,r,k)[0];bench.append(t)
            sub=[d for d in old if float(d['kappa'])==k and d['target'] and float(d['target'])==r]
            if sub:
                hist.append(np.median([float(d['capped_time']) for d in sub]))
                print('historical, k rho count cap-median',k,r,sum(bool(d['established']) for d in sub),hist[-1])
        print('flow at .02 .01 .005',bench,'ratio, slope',bench[-1]/bench[0],np.log(bench[-1]/bench[0])/np.log(4))
        print('historical capped ratio, slope (lower bound when zero)',hist[-1]/hist[0],np.log2(hist[-1]/hist[0])/2)
if __name__=='__main__':stats()
