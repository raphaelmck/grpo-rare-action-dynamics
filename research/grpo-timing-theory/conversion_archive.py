"""Retrospective CPU-only reduction from the two verified historical archives.
Stream read-only, no deserialization of model checkpoints or archive extraction.
"""
from pathlib import Path
import csv,hashlib,tarfile,json
import numpy as np
from flow import n,mult,R

root=Path('../../audit/results')
archives={'anchor':'290ab9e1a71f8169e81b31f24ed22a480da0544200952ecd4645c014edf004ef',
          'copyanchor':'97d0d4bb3728cbf284e69721b910751fc519812a6f9e1e7f0761008fc54635c3'}
def read_csv(file):
    with file.open() as stream: return list(csv.DictReader(stream))

def reduce(task):
    folder=root/('narval-'+task+'1')
    path=folder/(task+'-data.tar.gz')
    with path.open('rb') as stream:
        assert hashlib.file_digest(stream,'sha256').hexdigest()==archives[task]
    saved={int(a['index']):a for a in read_csv(folder/'seeds.csv')}
    probes={(int(a['seed']),int(a['step'])):a for a in read_csv(folder/'probes.csv')}
    blocks={}; stepdata={}
    with tarfile.open(path,'r|gz') as arc:
        for f in arc:
            if not f.name.endswith('/run.json'): continue
            j=int(f.name.split('/')[-2])
            row=json.load(arc.extractfile(f))
            arm='ABCD'[j%4]; seed=int(saved[j]['seed'])
            assert arm==saved[j]['anchor'] and row['config']['seed']==seed
            rows=row['history'][:600]
            p=np.array([x['train_probs'] for x in rows])
            q=np.exp([x['log_ref'] for x in rows])
            np.testing.assert_allclose(p.sum(1),1.,atol=1e-10)
            np.testing.assert_allclose(q.sum(1),1.,atol=1e-6)
            h,f,m=p.T
            dist=mult*np.prod(p[:,None,:]**n,axis=2)
            np.testing.assert_allclose(dist.sum(1),1.,atol=1e-12)
            raw=dist@R
            k=float(saved[j]['kappa'])
            kl=k*(q-p)
            E=8*m
            np.testing.assert_allclose(E.sum(),float(saved[j]['E']),rtol=1e-7)
            time=np.arange(1,len(E)+1)
            pr=dist[:,(n[:,2]>0)&(n[:,2]<8)].sum(1)
            np.testing.assert_allclose(pr,1-(1-m)**8-m**8,atol=1e-12)
            alone=dist[:,(n[:,0]==7)&(n[:,2]==1)].sum(1)
            mixedF=dist[:,(n[:,1]>0)&(n[:,2]>0)].sum(1)
            W=raw[:,2]
            blocks[j]=np.array([E.sum(),*E.reshape(3,-1).sum(1),pr.sum(),alone.sum(),
                               mixedF.sum(),W.sum(),-raw[:,1].sum(),kl[:,1].sum(),kl[:,2].sum(),
                               (time@E),np.sum(8*f),sum(x['reward_gradient'][2] for x in rows),
                               *np.sum([np.add(x['reward_gradient'],x['kl_gradient'])[1:] for x in rows],0)])
            if arm=='A':
                values=[]
                for step in (200,400,600):
                    t=step-1; prb=probes[seed,step]
                    assert int(prb['prompt'])==rows[t]['prompt']
                    c=.1*.9*q[t,1]/8
                    dF=c*(1/f[t]-1+7*f[t]/h[t])
                    dM=-c*m[t]*(1/f[t]-7/h[t])
                    probe=rows[t]['probe']
                    direct=np.array(probe['A']['kl_gradient'])-np.array(probe['B']['kl_gradient'])
                    np.testing.assert_allclose(direct[1:],[dF,dM],rtol=3e-5,atol=3e-7)
                    y=float(prb['diff_raw_miss'])
                    x=float(prb['diff_raw_flag'])
                    adam=float(prb['diff_miss'])
                    values.append([dF,dM/dF,y,y/dF,x/dF,adam])
                stepdata[j//4]=values
    assert len(blocks)==80 and len(stepdata)==20
    return (np.array([blocks[i] for i in range(80)]).reshape(20,4,-1),
            np.array([stepdata[i] for i in range(20)]))

def show(*a):
    print(*(f'{i:.7g}' if isinstance(i,(np.floating,float)) else i for i in a))
def report(task,v,pr):
    print(task,'arm E E1_200 E201_400 E401_600 mixedM loneM MwithF W neg_rewardF KL_F KL_M mean_draw_time flag_draws realized_W realized_gF realized_gM W_over_E')
    for arm,row in zip('ABCD',v.mean(0)):
        show(arm,*row[:11],row[11]/row[0],*row[12:],row[7]/row[0])
    dif=v[:,0]-v[:,1]
    for j,key in enumerate(['E','E1','E2','E3','mixedM','loneM','MwithF','W','neg_rewardF','KL_F','KL_M']):
        show('A-B',key,dif[:,j].mean(),(dif[:,j]>0).sum())
    inp=np.column_stack([dif[:,9]-dif[:,8],dif[:,7]+dif[:,10],dif[:,14:16]])
    rng=np.random.default_rng(62801)
    means=inp[rng.integers(20,size=(100000,20))].mean(1)
    for j,key in enumerate(('net_F','net_M','realized_F','realized_M')):
        show('A-B',key,inp[:,j].mean(),*np.quantile(means[:,j],[.025,.975]),(inp[:,j]>0).sum())
    print('A probes: step avg_dF median_dF max_abs_dM_over_dF avg_rawY avg_rawY_over_dF median_rawY_over_dF avg_rawX_over_dF avg_adamY')
    for t,p in [(200,pr[:,0]),(400,pr[:,1]),(600,pr[:,2]),('all',pr.reshape(-1,6))]:
        show(t,p[:,0].mean(),np.median(p[:,0]),abs(p[:,1]).max(),p[:,2].mean(),p[:,3].mean(),
            np.median(p[:,3]),p[:,4].mean(),p[:,5].mean())
    x,y=pr[:,:,0].ravel(),pr[:,:,3].ravel()
    show('amp_times_unit_plus_cov',x.mean()*y.mean(),np.mean((x-x.mean())*(y-y.mean())))
    return np.column_stack([dif[:,0],dif[:,7],pr.mean(1)[:,[0,2,3,5]],inp])
if __name__=='__main__':
    rng=np.random.default_rng(211226)
    a,b=[report(t,*reduce(t)) for t in archives]
    diff=a.mean(0)-b.mean(0)
    res=np.zeros((100000,len(diff)))
    for sign,p in [(1,a),(-1,b)]:
        res+=sign*p[rng.integers(20,size=(100000,20))].mean(1)
    print('retrospective independent-block bootstrap, max minus copy: point lower upper')
    for j,key in enumerate(['A-B_E','A-B_W','input_dF','raw_Y','raw_Y_per_input','Adam_Y','net_F','net_M','realized_F','realized_M']):
        show(key,diff[j],*np.quantile(res[:,j],[.025,.975]))
