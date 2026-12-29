"""Reproduce the 480 first head steps. Condition only on shared initial draws."""
from head import data
from tree import softmax,leaves,refs,aggregate
from train import sample,gradient,advantage
from decomposition import parts
from summarize import save,summary,D
import numpy as np

def analyze():
    x,z,r,n,end=data('ar')
    ref=refs(softmax(z[:n]),r[:n],3)
    bank=np.stack([ref['A'],ref['P']])
    out=[]
    for j in range(8):
        with np.load(D/f'rep{j}ar.npz') as run:
            u=np.stack([np.random.default_rng(s+2).random((8,3)) for s in run['seeds']])
            b=len(u)*2
            ids=np.repeat(run['order'][:,0],2)
            nodes,tokens,p,states,leaf=sample(x,z,np.zeros((b,64,10)),ids,np.repeat(u,2,axis=0))
            np.testing.assert_equal(leaf,run['draws'][0])
            q=bank[(np.arange(b)%2)[:,None,None],ids[:,None,None],nodes,tokens]
            label=r[ids[:,None],leaf]
            adv=advantage(np.where(label==1,-1.7,0.))
            g,_=gradient(states,p,tokens,q,adv,np.full(b,.1))
            delta=.003*g/(np.abs(g)+1e-8)
            truth=run['reads'][1].reshape(b,-1,3)
            vals=[]
            for i in range(n,end):
                y=z[i]+x[i]@delta
                np.testing.assert_allclose(aggregate(leaves(softmax(y),3),r[i]),truth[:,i],atol=1e-13)
                p0=softmax(z[i])
                a=leaves(p0,3)
                weight=(a*(r[i]==2))/a[r[i]==2].sum()-(r[i]==0)
                def linear(d):
                    dz=x[i]@d
                    score=dz-(p0*dz).sum(-1,keepdims=True)
                    path=score[:,0,:,None,None]+score[:,1:11,:,None]+score[:,11:].reshape(b,10,10,10)
                    return path.reshape(b,-1)@weight
                vals.append(np.column_stack([linear(g),linear(delta),parts(z[i],r[i],y)]))
            out.append((label.reshape(-1,2,8)[:,0],np.mean(vals,axis=0).reshape(-1,2,5)))
    labels,values=[np.concatenate(v) for v in zip(*out)]
    rows=[]
    for kind,idx in [('all',np.ones(len(labels),bool)),('all H',(labels==0).all(1)),
                     ('M no F',(labels==2).any(1)&(labels!=1).all(1)),('any F',(labels==1).any(1))]:
        rows.extend(summary(dict(draws=kind),values[idx],['sgd_slope','adam_linear','fixed','mix','total']))
    save('first.csv',rows)
if __name__=='__main__':analyze()
