import csv,sys
import numpy as np
from reduce import B
def wilson(p,n,z=1.95996398454):
    a=1+z*z/n
    mid=(p+z*z/(2*n))/a
    w=z/a*np.sqrt(p*(1-p)/n+z*z/(4*n*n))
    return mid-w,mid+w
def bounds(p,q,n):
    l,u=wilson(p,n);a,b=wilson(q,n)
    return p-q-np.hypot(p-l,b-q),p-q+np.hypot(u-p,q-a)
def score(path):
    v=np.loadtxt(path,delimiter=',',skiprows=1,dtype=int)
    cfg=np.loadtxt('fresh.in')
    lock=list(csv.DictReader(open('forecast.csv')))
    start=0
    with open('fresh.csv','w') as f:
        out=csv.DictWriter(f,fieldnames=list(lock[0])+['n','full','reduced','gap','low','high','confirmF','confirmR','confirmGap','innerErr','localErr','empErr'])
        out.writeheader()
        for i,row in enumerate(cfg):
            n=int(row[2]); a=v[start:start+2*n].reshape(2,n,5)
            assert np.all(a[:,:,0]==i) and (a[:,:,1]==np.arange(2)[:,None]).all()
            assert np.all(a[:,:,4]==np.arange(n)) and np.all(a[:,:,3]>=a[:,:,2])
            start+=2*n
            for z in lock:
                if int(z['id'])!=i:continue
                N=int(z['N'])
                p,q=(a[:,:,2]<=N).mean(1); x,y=(a[:,:,3]<=N).mean(1)
                lo,hi=bounds(p,q,n)
                r=dict(z,n=n,full=p,reduced=q,gap=p-q,low=lo,high=hi,confirmF=x,confirmR=y,confirmGap=x-y)
                for m in ['inner','local','emp']:
                    d=float(z[m+'F'])-p; e=float(z[m+'R'])-q
                    r[m+'Err']=np.max(np.abs([d,e,d-e]))
                out.writerow(r)
    assert start==len(v)
def read():
    return np.genfromtxt('fresh.csv',delimiter=',',names=True,dtype=None,encoding='utf8')
def metrics(a):
    print('n',len(a),'zero gap MAE %.3f'%np.mean(abs(a['gap'])))
    for m in ['inner','local','emp']:
        z=a[np.isfinite(a[m+'F'])]
        if len(z)==0:continue
        d=z[m+'F']-z['full']; e=z[m+'R']-z['reduced']
        print(m,len(z),'gap,arm MAE %.3f %.3f'%(np.mean(abs(d-e)),np.mean((abs(d)+abs(e))/2)), 'gap pass',sum(abs(d-e)<=.1),'joint pass',sum(z[m+'Err']<=.1))
if __name__=='__main__':
    score(sys.argv[1])
    a=read()
    t=a[a['target']==1]
    assert len(t)==78
    for z in t:
        if 11<=z['id']<43:continue
        print('%s %d %.3f %.3f gap %.3f [%.3f %.3f] conf %.3f pred %.3f err %.3f local err %.3f'%(z['name'],z['N'],z['full'],z['reduced'],z['gap'],z['low'],z['high'],z['confirmGap'],z['innerF']-z['innerR'],z['innerErr'],z['localErr']))
    c=t[11:43];print('corners',np.min(c['gap']),np.median(c['gap']),np.max(c['gap']),sum(c['gap']>=.1),sum(c['low']>.1))
    for u in [t[:47],t[47:54],t[54:],a[a['id']<47]]:
        metrics(u)
        metrics(u[(u['full']+u['reduced']>.1)&(u['full']+u['reduced']<1.9)])
