"""Additional descriptive endpoints. Original scoring reads only indices 0 through 79."""
import argparse,gzip,json,tarfile
from pathlib import Path
import numpy as np
from pilot import schedule
from switch_six import locked,assign,NAMES
from summarize_switch import WEIGHTS,analyze,score,paired,event
from preserve_measure import digest,DIGEST

def weights():
    w={k:v+[0,0] for k,v in WEIGHTS.items()}
    w.update(reset_early=[0,0,0,0,1,-1],history_sensitivity=[0,1,0,-1,-1,1],
             retained_minus_reset_A=[0,1,0,0,-1,0],retained_minus_reset_B=[0,0,0,1,0,-1],
             BA_minus_AB=[0,-1,1,0,0,0])
    return w

def summarize(v,idx):
    assert v.shape==(20,6) and np.isfinite(v).all()
    return dict(blocks=v.tolist(),means=dict(zip(NAMES,v.mean(0))),
                contrasts={k:paired(v@w,idx) for k,w in weights().items()})

def continuous(m,x,y):
    # First column of time is update 600, used only for the baseline.
    assert m.shape==x.shape==y.shape==(20,6,1801)
    res={'restricted_mean_m':m[:,:,1:].mean(2)}
    for label,q in [('x',x),('y',y),('m',m)]:
        for t in (600,601,620,650,700,1200,2400):
            res[f'{label}_{t}']=q[:,:,t-600]
        for a,b in [(601,650),(651,700)]:
            v=q[:,:,a-600:b-599].mean(2)
            res[f'{label}_{a}_{b}']=v
            res[f'{label}_{a}_{b}_minus_600']=v-q[:,:,0]
    return res

def late_score(m):
    # Discard the first 50 post-switch values, reset the streak and keep every block.
    assert m.shape==(20,6,1801)
    tau=np.array([[event(row[51:]>=.1) for row in block] for block in m])
    return np.maximum(0,1750-tau), (tau<=1750).astype(float)

def verify_run(run,i,release,hashes,base):
    src,arm=assign(i)
    j=src//4
    seed=137001+10*j
    assert (run['source'],run['arm'],run['index'],run['release'],run['seed'])==(src,arm,i,release,seed)
    assert run['post_sha']==hashes[f'{src}/post600.pt']
    rows=run['history']
    assert len(rows)==1800
    prompts,uniforms=schedule(seed,2400)
    for t,r in enumerate(rows,601):
        assert (r['step'],r['prompt'],r['uniform'])==(t,prompts[t-1],uniforms[t-1])
        assert r['natural']==np.searchsorted(np.cumsum(r['p'])[:2],r['uniform'],side='right').tolist()
        if t<=700 or t%50==0:
            assert r['optimizer']['clock']==(t-600 if i>=80 else t) and np.isfinite(r['step_norm'])
    if i>=80:
        assert 'reset_check' in rows[0]
        for k in ('prompt','p','uniform','natural','q','ref','advantages','kl_weights'):
            assert rows[0][k]==base[k],k
    ref=np.array([r['ref'] for r in rows])
    if arm[1]=='B':
        ref[:,0]+=.9*ref[:,1]
        ref[:,1]*=.1
    np.testing.assert_allclose(ref,[r['q'] for r in rows],rtol=4e-6,atol=2e-8)

def analyze_six(folder,path,out):
    release=locked(folder)
    assert digest(path)==DIGEST
    hashes={k:h for h,k in (r.split() for r in (folder/'post600.sha256').read_text().splitlines())}
    def read(i): return json.loads(gzip.decompress((folder/'results'/str(i)/'run.json.gz').read_bytes()))
    # The frozen primary scorer loads its own 80 runs with no reset data or significance changes.
    analyze(folder,path,out/'primary')
    idx=np.random.default_rng(260125).integers(20,size=(100000,20))
    indicators={k:np.zeros((20,6)) for k in ('main_Y','main_incidence','strict_Y','strict_incidence')}
    arrays={k:np.zeros((20,6,1801)) for k in ('m','x','y')}
    early={k:np.zeros((20,6,100)) for k in ('step_norm','kF','kM','exp_avg','exp_avg_sq','eval_f')}
    differences=[]
    with tarfile.open(path) as a:
        for j in range(20):
            first={}
            for r,i in enumerate([4*j+k for k in range(4)]+[80+2*j,81+2*j]):
                src,arm=assign(i)
                run=read(i)
                assert NAMES[r]==arm
                verify_run(run,i,release,hashes,first.get(arm[:2]))
                rows=run['history']
                if i<80: first[arm]=rows[0]
                prefix=json.loads(gzip.decompress(a.extractfile(f'results/{src}/parent.json.gz').read()))['history']
                history=prefix+rows
                panel=np.array([k['anchor_panel'] for k in rows])
                letters=np.array(run['letters'])
                assert panel.shape==(1800,128) and np.isfinite(panel).all() and ((0<=panel)&(panel<=1)).all()
                screen=json.loads(a.extractfile(f'results/{src}/prompts.json').read())
                assert letters.shape==(128,) and set(letters)=={0,1,2}
                assert letters.tolist()==[p['role_to_letter'][2] for p in screen[256:384]]
                ev=np.array([k['eval'] for k in history])
                pos=np.array([k['positions'] for k in history])
                check=score(ev[:,2],pos)
                ev[600:,2]=panel.mean(1)
                pos[600:]=np.column_stack([panel[:,letters==q].mean(1) for q in range(3)])
                result=score(ev[:,2],pos)
                if result!=check:
                    differences.append(dict(index=i,anchor=result,measurement=check))
                for k,v in indicators.items():
                    endpoint,field=k.split('_')
                    v[j,r]=result[endpoint][field]
                for col,label in enumerate(('x','y','m')): arrays[label][j,r]=ev[599:,col]
                for n,row in enumerate(rows[:100]):
                    for key in ('step_norm','eval_f'): early[key][j,r,n]=row[key]
                    for key in ('exp_avg','exp_avg_sq'): early[key][j,r,n]=row['optimizer'][key]
                    early['kF'][j,r,n],early['kM'][j,r,n]=row['kl_gradient'][1:]
    stats=continuous(**arrays)
    stats.update(indicators)
    stats['late_Y'],stats['late_incidence']=late_score(arrays['m'])
    for k,v in early.items():
        stats[k+'_601']=v[:,:,0]
        for start in (0,50): stats[f'{k}_{601+start}_{650+start}']=v[:,:,start:start+50].mean(2)
    result={k:summarize(v,idx) for k,v in stats.items()}
    for k in ('main_incidence','strict_incidence','late_incidence'):
        cens=1-stats[k]
        result[k]['joint_censor']=(cens.T@cens).tolist()
        result[k]['confirmed']=stats[k].sum(0).tolist()
    write_diagnostics(out,result,indicators,differences)
    np.savez_compressed(out/'diagnostic.npz',**arrays,**early)

def write_diagnostics(out,result,indicators,differences):
    main=json.loads((out/'primary/results.json').read_text())['estimates']
    for k in indicators:
        for arm in NAMES[:4]: assert np.isclose(result[k]['means'][arm],main[k]['arms'][arm])
    gap=result['main_Y']['contrasts']['BA_minus_AB']
    for k in ('mean','lo','hi','loo_min','loo_max'):
        assert np.isclose(gap[k],main['forecasts']['timing']['terms']['AB_BA'][k])
    d=np.array(result['main_Y']['blocks'])[:,2]-np.array(result['main_Y']['blocks'])[:,1]
    bundle=dict(order=NAMES,secondary=result,readout_disagreements=differences,
                middle_only=dict(C_AB_minus_C_BA=gap,strictly_positive=bool(gap['mean']>0),
                                 loo_positive=int((d.sum()-d>0).sum())),
                joint_timing_status=main['forecasts']['timing']['status'])
    (out/'diagnostic.json').write_text(json.dumps(bundle,allow_nan=False,indent=2))

if __name__=='__main__':
    a=argparse.ArgumentParser()
    for arg in ('folder','path','out'): a.add_argument(arg,type=Path)
    analyze_six(**vars(a.parse_args()))
