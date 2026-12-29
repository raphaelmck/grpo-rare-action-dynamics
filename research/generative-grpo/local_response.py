"""Enumerate the conditional k3 response to allocation at the common start."""
import csv
from pathlib import Path
import numpy as np
from train import features
from tree import load, refs, aggregate, leaves, softmax


def contrast(x,base,prop,kappa,length):
    # Per-depth terms. Parent visit probabilities under the initial sampling policy.
    start=0
    visit=np.ones((len(base),1))
    gradients=[]
    for depth in range(length):
        end=start+visit.shape[1]
        q=base[:,start:end]
        diff=q-prop[:,start:end]
        gradients.append(kappa/length*x[:,start:end].transpose(0,2,1)@(visit[...,None]*diff))
        visit=(q*visit[...,None]).reshape(len(base),-1)
        start=end
    return np.array(gradients)


def val(z,r,length):
    a=aggregate(leaves(softmax(z),length),r)
    h,f,m=a.T
    return np.stack((m,np.log(m/h),f,np.log(f/h),np.log(m/f)),axis=-1)


def slope(z,dz,r,length):
    q=softmax(z)
    score=dz-(q*dz).sum(-1,keepdims=True)
    total=np.zeros((len(z),1))
    start=0
    for _ in range(length):
        end=start+total.shape[1]
        total=(total[...,None]+score[:,start:end]).reshape(len(z),-1)
        start=end
    p=leaves(q,length)
    h,f,m=aggregate(p,r).T
    dh,df,dm=aggregate(p*total,r).T
    exact=np.stack((dm,dm/m-dh/h,df,df/f-dh/h,dm/m-df/f),axis=-1)
    eps=1e-4/max(1,np.max(np.abs(dz)))
    numeric=(val(z+eps*dz,r,length)-val(z-eps*dz,r,length))/(2*eps)
    np.testing.assert_allclose(numeric,exact,atol=2e-8,rtol=1e-6)
    return exact


def main(root,path):
    with path.open("x") as f:
        out=csv.writer(f)
        out.writerow(["task","features","train","test","depth","M","MH","F","FH","MF"])
        for task in ("sort","copy","reverse"):
            _,xs,r,z,h=load(root/(task+".npz"))
            z/=3
            length=len(xs[0])
            base=softmax(z)
            prop=refs(base,r,length)["P"]
            for rank in [64,0]:
                x=features(h,rank)
                if rank==0:
                    x*=np.sqrt(64/x.shape[-1]) # match feature norm
                grad=contrast(x,base,prop,.1,length)
                for tag,g in list(enumerate(grad,1))+[("all",grad.sum(0))]:
                    table=np.array([slope(z,x@w,r,length) for w in g])
                    for j,row in enumerate(table):
                        for i,arr in enumerate(row):
                            out.writerow([task,rank or h.shape[-1],xs[j],xs[i],tag,*arr])
                    same=np.eye(len(xs),dtype=bool)
                    if task=="sort" or tag=="all":
                        print(task,rank or h.shape[-1],tag,"same",table[same].mean(0).round(7),
                              "other",table[~same].mean(0).round(7),"same +",(table[same]>0).sum(0))

if __name__=="__main__":
    import sys
    main(*map(Path,sys.argv[1:]))
