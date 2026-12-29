"""Small independent and cross-implementation checks on study records."""
import numpy as np
import torch
from live import draw
from tasks import roles
from train import sample,gradient,advantage
from tree import softmax,refs
from head import data
from tied import check,tie,backward
from summarize import D
from panels import choice,digits

def main():
    torch.set_num_threads(1)
    check(False);check(True)
    for kind in ['three','five','ar','matched']:
        x,z,r,n,end=data(kind)
        with np.load(D/('zero'+kind+'.npz')) as file:
            for field in ('reads','draws'):
                a=file[field]
                if field=='reads':np.testing.assert_equal(a[:,:,0],a[:,:,1])
                else:np.testing.assert_equal(a[:,::2],a[:,1::2])
        with np.load(D/('rep0'+kind+'.npz')) as file:
            w=file['weights']
            final=file['reads'][-1].reshape(len(w),len(x),3)
            for i in [0,n-1,n,end-1]:
                y=z[i]+x[i]@w
                p=softmax(y)
                if kind=='ar':
                    seq=(p[:,0,:,None,None]*p[:,1:11,:,None]*p[:,11:].reshape(-1,10,10,10)).reshape(len(w),1000)
                else:seq=p[:,0]
                oracle=np.stack([seq[:,r[i]==j].sum(1) for j in range(3)],1)
                np.testing.assert_allclose(oracle,final[:,i],atol=2e-13,rtol=0.)
        print(kind,'zero placebo and independent endpoint sums passed')
        if kind in ('five','matched'):continue
        length=3 if kind=='ar' else 1
        rng=np.random.default_rng(848112)
        ref=refs(softmax(z[:8]),r[:8],length)
        if length==3:
            from tree import leaves
            p=softmax(z[:8])
            base=leaves(p,3)
            wt=base*(r[:8]==2)
            wt/=wt.sum(1,keepdims=True)
            k=rng.normal(size=p.shape)
            grad=[]
            for arith in [False,True]:
                q=tie(p,base,wt,arith)
                grad.append(backward(p,q,wt,k,arith))
            np.testing.assert_allclose(*grad,atol=1e-12)
            q=softmax(z[:8]+rng.normal(size=p.shape))
            target=leaves(tie(q,base,wt,True),3)
            original=leaves(q,3)
            for j in range(3):
                np.testing.assert_allclose((target*(r[:8]==j)).sum(1),(original*(r[:8]==j)).sum(1),atol=1e-13)
        for kappa in [0.,.1]:
            for key in 'AP':
                w=rng.normal(size=(8,64,z.shape[-1]))*.01
                u=rng.random((8,8,length))
                idx=np.arange(8)
                nodes,tkn,pr,states,leaf=sample(x,z,w,idx,u)
                q=ref[key][idx[:,None,None],nodes,tkn]
                rewards=np.where(r[idx[:,None],leaf]==1,-1.7,0.)
                g,_=gradient(states,pr,tkn,q,advantage(rewards),np.full(8,kappa))
                for i in idx:
                    ww=torch.tensor(w[i],requires_grad=True)
                    y=torch.tensor(z[i])+torch.tensor(x[i])@ww
                    loss,out,lp,lq=draw(y,ref[key][i],r[i],u[i],kappa)
                    loss.backward()
                    np.testing.assert_equal(out,leaf[i])
                    np.testing.assert_allclose(ww.grad.numpy(),-g[i],atol=3e-14,rtol=0.)
        print(kind,'live draws and autograd vs independent sampled update passed')
if __name__=='__main__':main()
