import numpy as np
from summarize import D,summary,metrics,names,save
from panels import digits

def analyze():
    rows=[];by_prompt=[]
    for group,count in [('neutral',4),('flat',2),('pilot',1)]+[(f'split{i}',1) for i in range(6)]:
        chunks=[]
        for j in range(count):
            if group=='pilot':fn=['par','tp','ap']
            elif group.startswith('split'):fn=['s'+k+group[-1] for k in ('free','tied','arith')]
            else:fn=[k+('flat' if group=='flat' else '')+str(j) for k in ('free','tied','arith')]
            reads=[]
            for i,f in enumerate(fn):
                with np.load(D/(f+'.npz')) as file:
                    if i==0:order,first,ticks,seeds=file['order'],file['draws'][0],file['ticks'],file['seeds']
                    else:
                        np.testing.assert_equal(file['order'],order)
                        np.testing.assert_equal(file['draws'][0],first)
                        np.testing.assert_equal(file['seeds'],seeds)
                        np.testing.assert_equal(file['ticks'],ticks)
                    reads.append(file['reads'])
                    np.testing.assert_allclose(reads[0][0],reads[-1][0],atol=1e-14)
            chunks.append(np.stack(reads,2))
        a=np.concatenate(chunks,1)
        for t,arr in zip(ticks,a):
            for label,sl in [('train',slice(64)),('test',slice(64,116)),('reordered',slice(116,None))]:
                if arr.shape[3]==116 and label=='reordered':continue
                values=metrics(arr[:,:,:,sl])
                v=values.mean(3)
                conditions={'free':v[:,0],'geometric':v[:,1],'arithmetic':v[:,2]}
                if t==100 and label=='test' and group in ('neutral','flat'):
                    for j,k in enumerate(conditions):
                        for i,d in enumerate((values[:,j,0]-values[:,j,1]).mean(0)):
                            by_prompt.append(dict(group=group,method=k,input=digits()[64+i],**dict(zip(names,d))))
                delta=v[:,:,0]-v[:,:,1]
                conditions.update({'geo - free':delta[:,[1,0]],'arith - free':delta[:,[2,0]],'geo - arith':delta[:,[1,2]]})
                for k,y in conditions.items():
                    tags=dict(group=group,t=t,panel=label,condition=k)
                    res=summary(tags,y,names)
                    rows.extend(res)
                    if t==100 and label=='test' and group!='pilot':
                        print(group,k,*[round(row['delta'],5) for row in res[2:4]],*[round(res[3][a],5) for a in ('low','high')])
    save('sensitivity.csv',rows)
    save('intervention-targets.csv',by_prompt)
if __name__=='__main__':analyze()
