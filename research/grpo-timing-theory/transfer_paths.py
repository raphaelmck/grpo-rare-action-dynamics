"""Fresh replay + controlled CPU comparisons using the historical sampling functions."""
import numpy as np
from transfer_check import train,tree,x,z,r,p,L,bank,D,gap,split,quadratic,test,archive

def run(seeds, flat=False, opt='adam', mode='sample', rate=.003, features=x):
    n = 2*len(seeds)
    order = np.stack([np.random.default_rng(s+1).integers(64,size=100) for s in seeds])
    u = np.stack([np.random.default_rng(s+2).random((100,8,3)) for s in seeds])
    arm = np.arange(n)%2
    w = np.zeros((n,64,10))
    mom = np.zeros_like(w)
    sq = np.zeros_like(w)
    for t in range(100):
        ids = np.repeat(order[:,t],2)
        nodes,tokens,probs,states,leaf = train.sample(features,z,w,ids,np.repeat(u[:,t],2,axis=0))
        q = bank[arm[:,None,None],ids[:,None,None],nodes,tokens]
        label = r[ids[:,None],leaf]
        adv = train.advantage(np.where((label==1)&(not flat),-1.7,0.))
        g,_ = train.gradient(states,probs,tokens,q,adv,np.full(n,.1 if mode=='sample' else 0.))
        if mode=='prefix':
            xi = features[ids]
            prob = tree.softmax(z[ids]+xi@w)
            reach = np.concatenate([np.ones((n,1)),prob[:,0],
                        (prob[:,0,:,None]*prob[:,1:11]).reshape(n,100)],axis=1)
            g += .1*xi.transpose(0,2,1)@((bank[arm,ids]-prob)*reach[...,None])/3
        if opt=='adam':
            mom = .9*mom+.1*g
            sq = .999*sq+.001*g*g
            w += rate*(mom/(1-.9**(t+1)))/(np.sqrt(sq/(1-.999**(t+1)))+1e-8)
        elif opt=='sgd':
            w += rate*g
        else:
            raise ValueError(opt)
    return w

def summarize(w):
    a,b,c = [gap(split(s*w,test)) for s in [.075,.45,1.]]
    q = gap(quadratic(w,test))
    np.testing.assert_allclose(q[:,2:].sum(1),c[:,3],atol=2e-12)
    return np.column_stack([a[:,0],b[:,0],c,c[:,0]-q[:,2],c[:,0]-c[:,3],q])

names = 'small mid total linear norm mix Mpp within_first within_leaf Qnorm Qmix J1 J2 J3'.split()
def report(v):
    rng = np.random.default_rng(128453)
    ind = rng.integers(len(v),size=(10000,len(v)))
    for name,row in zip(names,v.T):
        lo,hi = np.quantile(row[ind].mean(1),[.025,.975])
        print(f'{name:14s} {row.mean(): .7f} [{lo: .7f},{hi: .7f}] wins {sum(row>0)}/{len(row)}')
    for s,k in [(.075,0),(.45,1),(1.,2)]:
        actual = v[:,k]
        lin = s*v[:,3]
        quad = lin+s**2*v[:,9:11].sum(1)
        print('scale, linear & quadratic forecasts [mean, MAE, correct signs]',s,
              *[(round(float(t.mean()),6),round(float(abs(actual-t).mean()),6),int(sum(t*actual>0))) for t in [lin,quad]])

if __name__ == '__main__':
    old = 7363001+10*np.arange(30)
    with np.load(archive/'out.npz') as res:
        arr = res['weights'].reshape(30,8,64,10)
    for j in [0,4]:
        w = run(old,flat=j==4)
        np.testing.assert_allclose(w,arr[:,j:j+2].reshape(-1,64,10),rtol=0,atol=1e-12)
        print('Archive replay OK, flat',j==4)
        report(summarize(w))
    seeds = 8371001+10*np.arange(384)
    fresh = np.vstack([summarize(run(b)) for b in np.split(seeds,12)])
    print('Fresh')
    report(fresh)
    np.savetxt('transfer_fresh.csv',np.column_stack([seeds,fresh]),delimiter=',',
               fmt=['%d']+['%.14g']*len(names),header='seed,'+','.join(names),comments='')
