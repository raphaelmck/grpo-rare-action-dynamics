"""Paired statistics for the switch. Planning mode only uses historical A/B parents."""
import argparse, csv, gzip, json, tarfile
from pathlib import Path
import numpy as np
from scipy import stats
from reference_switch import ARMS,assignment,authorize
from pilot import schedule
from preserve_measure import digest,DIGEST

N=20
H=2400
WEIGHTS=dict(early_B=[0,1,0,-1],early_A=[1,0,-1,0],late_A=[1,-1,0,0],late_B=[0,0,1,-1],
             early=[.5,.5,-.5,-.5],late=[.5,-.5,.5,-.5],interaction=[1,-1,-1,1],total=[1,0,0,-1])
PRIMARY=('early_B','late_A')
TCRIT=stats.t.ppf(.9875,N-1)
def event(hit):
    streak=0
    for t,b in enumerate(hit,1):
        streak=streak+1 if b else 0
        if streak==20: return t
    return H+1

def score(m,pos):
    assert m.shape==(H,) and pos.shape==(H,3)
    assert np.isfinite(m).all() and np.isfinite(pos).all()
    result={}
    for name,hits in [('main',m>=.1),('strict',pos.min(1)>=.5)]:
        t=event(hits)
        result[name]=dict(time=t if t<=H else None,capped=min(t,H),Y=H-min(t,H),incidence=int(t<=H))
    return result

def paired(d,idx):
    assert d.shape==(N,)
    x=d.mean()
    se=d.std(ddof=1)/np.sqrt(N)
    q=np.quantile(d[idx].mean(1),[.025,.975])
    loo=(d.sum()-d)/(N-1)
    return dict(mean=x,sd=d.std(ddof=1),se=se,lo=q[0],hi=q[1],loo_min=loo.min(),loo_max=loo.max(),
        positive=int((d>0).sum()),negative=int((d<0).sum()),tie=int((d==0).sum()))

def estimate(mat,idx,*,primary=False):
    result={}
    for key,w in WEIGHTS.items():
        d=mat@w
        z=paired(d,idx)
        if primary and key in PRIMARY:
            half=TCRIT*z['se']
            z.update(sim_low=z['mean']-half,sim_high=z['mean']+half,
                     positive_gate=bool(z['se']>0 and z['mean']>half))
        result[key]=z
    return result

def planning(path,archive=None):
    with path.open() as f: rows=list(csv.DictReader(f))
    assert len(rows)==80
    a,b=[[r for r in rows if r['anchor']==arm] for arm in 'AB']
    assert [r['seed'] for r in a]==[r['seed'] for r in b] and len(a)==20
    y=np.array([int(v['T'])-int(u['T']) for u,v in zip(a,b)])
    d=np.array([int(bool(u['established']))-int(bool(v['established'])) for u,v in zip(a,b)])
    print('Historical A-B Y, SD, SE, 97.5% half-width, incidence difference and discordance')
    print(y.mean(),y.std(ddof=1),y.std(ddof=1)/np.sqrt(N),TCRIT*y.std(ddof=1)/np.sqrt(N),d.mean(),sum(d>0),sum(d<0))
    for sd in (300,y.std(ddof=1),650):
        def power(delta):
            nc=delta*np.sqrt(N)/sd
            return stats.nct.sf(TCRIT,N-1,nc)+stats.nct.cdf(-TCRIT,N-1,nc)
        print('SD, half-width, approximate two-sided power for effects 100,200,300,400,500')
        print(*(round(z,4) for z in [sd,TCRIT*sd/np.sqrt(N),*[power(d) for d in (100,200,300,400,500)]]))
    if archive:
        assert digest(archive)==DIGEST
        times=[]
        with tarfile.open(archive) as a:
            for i in range(80):
                if i%4>=2: continue
                def get(k): return json.loads(gzip.decompress(a.extractfile(k).read()))
                probes=sum(get(k)['seconds'] for k in a.getnames() if k.startswith(f'results/{i}/probe-'))
                times.append((get(f'results/{i}/parent.json.gz')['elapsed']-probes)/600)
        print('Parent seconds/update excluding timed probes, mean and 10/90 percentiles',np.mean(times),np.percentile(times,[10,90]))
        print('Expected slice hours, 144k steps + 100 s startup/job',(144000*np.mean(times)+8000)/3600)

def trajectories(folder,path):
    release=authorize(folder)
    assert digest(path)==DIGEST
    meta=[]
    series={}
    with tarfile.open(path) as a:
        for i in range(80):
            source,arm=assignment(i)
            run=json.loads(gzip.decompress((folder/'results'/str(i)/'run.json.gz').read_bytes()))
            prefix=json.loads(gzip.decompress(a.extractfile(f'results/{source}/parent.json.gz').read()))
            assert (run['source'],run['arm'],run['index'],run['release'])==(source,arm,i,release)
            seed=137001+10*(i//4)
            assert run['seed']==prefix['config']['seed']==seed
            assert prefix['config']['arm']==arm[0]
            rows=prefix['history']+run['history']
            assert len(rows)==H
            prompts,u=schedule(seed,H)
            for t,r in enumerate(rows):
                assert (r['step'],r['prompt'],r['uniform'])==(t+1,prompts[t],u[t])
                assert np.searchsorted(np.cumsum(r['p'])[:2],u[t],side='right').tolist()==r['natural']
            ref=np.array([r['ref'] for r in rows])
            q=ref.copy()
            for sl,letter in [(slice(None,600),arm[0]),(slice(600,None),arm[1])]:
                if letter=='B':
                    q[sl,0]+=.9*q[sl,1]
                    q[sl,1]*=.1
            np.testing.assert_allclose(q,np.array([r['q'] for r in rows]),rtol=4e-6,atol=2e-8)
            m=np.array([r['eval'][2] for r in rows])
            pos=np.array([r['positions'] for r in rows])
            letters=np.array(run['letters'])
            panel=np.array([r['anchor_panel'] for r in rows[600:]])
            assert panel.shape==(1800,128) and set(letters)=={0,1,2}
            check=score(m,pos)
            m[600:]=panel.mean(1)
            pos[600:]=np.column_stack([panel[:,letters==j].mean(1) for j in range(3)])
            assert np.max(m[:600])<.01 and np.max(pos[:600].min(1))<.01
            result=score(m,pos)
            meta.append(dict(index=i,seed=seed,arm=arm,events=result,measurement_precision=check,job=run['job']))
            p=np.array([r['p'] for r in rows])
            d=np.array([r['natural'] for r in rows])
            adv=np.array([r['advantages'] for r in rows])
            kl=np.array([r['kl_gradient'] for r in rows])
            v=dict(m=m,x=[r['eval'][0] for r in rows],y=[r['eval'][1] for r in rows],
                   min_position=pos.min(1),train_f=p[:,1],train_m=p[:,2],expected=8*p[:,2],
                   draws=(d==2).sum(1),rM=((d==2)*adv).mean(1),rF=((d==1)*adv).mean(1),
                   kM=kl[:,2],kF=kl[:,1])
            for endpoint in result:
                v[endpoint]=np.arange(1,H+1)>=(result[endpoint]['time'] or H+1)
            for name,val in v.items(): series.setdefault(name,[]).append(val)
            for name in ('eval_f','eval_kl'):
                series.setdefault(name,[]).append([r[name] for r in rows[600:]])
    return meta,{k:np.asarray(v,dtype=float).reshape(N,4,-1) for k,v in series.items()}

def analyze(folder,path,out):
    meta,series=trajectories(folder,path)
    out.mkdir(parents=True,exist_ok=True)
    idx=np.random.default_rng(260125).integers(N,size=(100000,N))
    from switch_forecasts import score as score_forecasts, windows
    summary=dict(forecasts=score_forecasts(series,meta,idx),windows=windows(series))
    for endpoint in ('main','strict'):
        for field in ('Y','incidence'):
            matrix=np.array([r['events'][endpoint][field] for r in meta],float).reshape(N,4)
            est=estimate(matrix,idx,primary=(endpoint=="main" and field=="Y"))
            if field=='incidence':
                for key in ('early_B','early_A','late_A','late_B','total'):
                    est[key]['discordant_plus']=est[key]['positive']
                    est[key]['discordant_minus']=est[key]['negative']
            summary[endpoint+'_'+field]=dict(arms=dict(zip(ARMS,matrix.mean(0))),effects=est,
                blocks={k:(matrix@v).tolist() for k,v in WEIGHTS.items()})
        inc=summary[endpoint+'_incidence']
        inc['censored']={arm:int(round(N*(1-m))) for arm,m in inc['arms'].items()}
    for name in ('expected','draws','rM','rF','kM','kF'):
        series['cumulative_'+name]=series[name].cumsum(2)
    for k in ('m','y','x','main','strict'):
        for t in (600,620,700,800,1000,1200,1600,2000,2400):
            summary[f'{k}_{t}']=estimate(series[k][:,:,t-1],idx)
    profiles={}
    for name,v in series.items():
        assert np.isfinite(v).all()
        profiles[name+'_arms']=v.mean(0)
        profiles[name+'_se']=v.std(0,ddof=1)/np.sqrt(N)
        for key,w in WEIGHTS.items():
            x=np.einsum('bat,a->bt',v,w)
            profiles[name+'_'+key]=np.stack([x.mean(0),x.std(0,ddof=1)/np.sqrt(N)])
    np.savez_compressed(out/'blocks.npz',**series)
    np.savez_compressed(out/'profiles.npz',**profiles)
    (out/'results.json').write_text(json.dumps(dict(metadata=meta,estimates=summary),allow_nan=False,indent=2))

if __name__=='__main__':
    a=argparse.ArgumentParser()
    a.add_argument('--plan',type=Path)
    a.add_argument('--archive',type=Path)
    a.add_argument('--scored',type=Path,nargs=3,metavar=('FOLDER','ARCHIVE','OUT'))
    args=a.parse_args()
    if args.plan: planning(args.plan,args.archive)
    elif args.scored: analyze(*args.scored)
    else: a.error('Specify --plan or --scored')
