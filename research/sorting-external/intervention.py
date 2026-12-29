from summarize import D,summary,metrics,names,save
import numpy as np

def analyze():
    rows=[];blocks=[]
    for group,count in [('neutral',4),('flat',2),('pilot',1)]:
        pair=[]
        for j in range(count):
            fileids=['par','tp'] if group=='pilot' else [f"{k}{'flat' if group=='flat' else ''}{j}" for k in ('free','tied')]
            with np.load(D/(fileids[0]+'.npz')) as f,np.load(D/(fileids[1]+'.npz')) as g:
                for k in ('order','seeds','ticks'):np.testing.assert_equal(f[k],g[k])
                np.testing.assert_equal(f['draws'][0],g['draws'][0])
                np.testing.assert_allclose(f['reads'][0],g['reads'][0],atol=1e-14)
                ticks=f['ticks']
                pair.append(np.stack([f['reads'],g['reads']],2))
        a=np.concatenate(pair,1)
        for t,arr in zip(ticks,a):
            for label,sl in [('train',slice(64)),('test',slice(64,116)),('reordered',slice(116,None))]:
                v=metrics(arr[:,:,:,sl]).mean(3)
                conditions={'free':v[:,0],'tied':v[:,1],'tied minus free':(v[:,:,0]-v[:,:,1])[:,::-1]}
                for k,y in conditions.items():
                    tags=dict(group=group,t=t,panel=label,condition=k)
                    res=summary(tags,y,names)
                    rows.extend(res)
                    if t==100 and label=='test':
                        for row in res[1:4]:print(*[round(v,5) if isinstance(v,float) else v for v in row.values()])
                        for i,d in enumerate(y[:,0]-y[:,1]):blocks.append(dict(**tags,index=i,**dict(zip(names,d))))
    save('intervention.csv',rows)
    save('intervention-blocks.csv',blocks)
if __name__=='__main__':analyze()
