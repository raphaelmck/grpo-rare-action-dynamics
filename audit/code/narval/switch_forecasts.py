"""Independent theory forecasts, evaluated only on complete matched study records."""
import json
from pathlib import Path
import numpy as np
from preserve_measure import digest

def verify(folder):
    cfg=json.loads((folder/'switch-gates.json').read_text())
    for file,k in [('switch-predictions.md','prediction_sha256'),('switch-protocol.md','protocol_sha256')]:
        assert digest(folder/file)==cfg[k]
    assert cfg['arms']==['AA','AB','BA','BB'] and cfg['blocks']==20 and cfg['horizon']==2400
    assert cfg['baseline_update']==600 and cfg['window_inclusive']==[1001,1200]
    assert cfg['timing_order']==['AA','BA','AB','BB']
    return cfg

def summarize(inputs,idx,transform):
    # Apply nonlinear margins to pooled draws. Never average signed per-block gates.
    avg=inputs.mean(0)
    draws=inputs[idx].mean(1)
    loo=(inputs.sum(0)-inputs)/19
    point=transform(avg)
    full=transform(draws)
    sensitivity=transform(loo)
    names=list(point)
    stats={}
    for k in names:
        lo,hi=np.quantile(full[k],[.025,.975])
        stats[k]=dict(mean=float(point[k]),lo=float(lo),hi=float(hi),
                      loo_min=float(sensitivity[k].min()),loo_max=float(sensitivity[k].max()))
    return stats,sensitivity

def relaxation(x):
    dx,dy,ex,ey=np.moveaxis(x,-1,0)
    return dict(Dx=dx,Dy=dy,Ex=ex,Ey=ey,contraction=dx-abs(ex),retention=ey*dx-abs(ex)*dy)

def timing(x):
    aa,ab,ba,bb=np.moveaxis(x,-1,0)
    return dict(AA=aa,AB=ab,BA=ba,BB=bb,BA_AA=ba-aa,AB_BA=ab-ba,BB_AB=bb-ab)

def decision(X,idx,fn,criteria):
    stats,loo=summarize(X,idx,fn)
    passed=all(stats[k]['mean']>0 for k in criteria)
    return dict(status='pass' if passed else 'fail',terms=stats,blocks=X.tolist(),
                loo_passes=int(np.logical_and.reduce([loo[k]>0 for k in criteria]).sum()))

def score(series,meta,idx):
    ans=dict(relaxation={'status':'incomplete'},timing={'status':'incomplete'})
    inputs=[]
    for name in ('x','y'):
        if name not in series: break
        a=np.asarray(series[name])
        if a.shape!=(20,4,2400) or not np.isfinite(a[:,:,:1200]).all(): break
        assert np.array_equal(a[:,0,599],a[:,1,599]) and np.array_equal(a[:,2,599],a[:,3,599])
        aa,ab,ba,bb=a[:,:,1000:1200].mean(2).T
        inputs.extend([a[:,0,599]-a[:,2,599],((aa-ba)+(ab-bb))/2])
    if len(inputs)==4:
        ans['relaxation']=decision(np.stack(inputs,axis=1)[:,[0,2,1,3]],idx,relaxation,['contraction','retention'])
    if len(meta)==80 and all('capped' in r.get('events',{}).get('main',{}) for r in meta):
        c=np.array([r['events']['main']['capped'] for r in meta],float).reshape(20,4)
        if np.isfinite(c).all():
            ans['timing']=decision(c,idx,timing,['BA_AA','AB_BA','BB_AB'])
            inc=np.array([r['events']['main']['incidence'] for r in meta]).reshape(20,4)
            ans['timing']['joint_censor_matrix']=((1-inc).T@(1-inc)).tolist()
            ans['timing']['confirmed']=inc.sum(0).tolist()
    return ans

def windows(series):
    out=[]
    for name in ('x','y','m','eval_f'):
        if name not in series: continue
        v=series[name]
        start=2400-v.shape[2]
        for j in range(0,v.shape[2],200):
            blocks=v[:,:,j:j+200].mean(2)
            aa,ab,ba,bb=blocks.T
            out.append(dict(metric=name,first=start+j+1,last=start+j+200,arms=blocks.mean(0).tolist(),
                            late_A=(aa-ba).tolist(),late_B=(ab-bb).tolist()))
    return out
