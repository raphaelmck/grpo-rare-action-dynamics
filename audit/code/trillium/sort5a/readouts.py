"""Deterministic CPU readouts. References are applied only in offline coefficient diagnostics."""
import numpy as np
from scipy.special import log_softmax, softmax, gammaln
from study import PANELS, ORDERS, marks

COORD="MH FH MF logM logF logH center M F H U share logUH logShare pass".split()
PROBS=set("M F H U share pass".split())
COUNTS=np.array([(i,j,8-i-j) for i in range(9) for j in range(9-i)])
LM=gammaln(9)-gammaln(COUNTS+1).sum(1)


def coordinates(z):
    h,f,m=np.moveaxis(log_softmax(z.astype(float),axis=-1),-1,0)
    u=np.logaddexp(m,f)
    out=np.stack([m-h,f-h,m-f,m,f,h,m-(h+f)/2,np.exp(m),np.exp(f),np.exp(h),
                  np.exp(u),np.exp(m-u),u-h,m-u,np.exp(h)+np.exp(m)],-1)
    assert np.isfinite(out).all()
    return out


def identities(x):
    for i,r in [(0,x[...,12]+x[...,13]),(2,x[...,0]-x[...,1]),(6,x[...,0]-x[...,1]/2),
                (10,x[...,7]+x[...,8]),(14,x[...,7]+x[...,9])]:
        np.testing.assert_allclose(x[...,i],r,rtol=0,atol=2e-11)


def panels(a,c,masks,selected):
    disp=coordinates(a["panel"]).mean(1)
    identities(disp)
    ticks=marks(c)
    z=a["panel"][ticks]
    held=coordinates(z)
    order=coordinates(a["orders"])
    aux=coordinates(a["aux"]).reshape(len(ticks),len(PANELS),384,-1)
    grid={}
    parts,letters=masks["test"]
    for name,keep in parts.items():
        if not keep.any():
            assert c["technical"]
            continue
        grid["display/"+name]=held[:,keep].mean(1)
        grid["balanced/"+name]=order[:,:,keep].mean((1,2))
    other=np.arange(6)[:,None]!=selected[None,:]
    grid["unseen"]=order[:,other].mean(1)
    for k,perm in enumerate(ORDERS):
        grid["order/"+"".join("ABC"[i] for i in perm)]=order[:,k].mean(1)
    for k,name in enumerate("ABC"):
        slots=np.array([p[2]==k for p in ORDERS])
        grid["balanced_letter/"+name]=order[:,slots].mean((1,2))
        if (letters==k).any():
            grid["display_letter/"+name]=held[:,letters==k].mean(1)
    for k,name in enumerate(PANELS):
        grid["control/"+name]=aux[:,k].mean(1)
    for v in grid.values():
        identities(v)
    np.testing.assert_allclose(grid["display/all"],disp[ticks],atol=1e-12)
    return disp,grid


def rewards(n,v):
    i,j,k=np.moveaxis(n.astype(float),-1,0)
    s=np.sqrt((i*j*1.7**2+j*k*(1.7+v)**2+i*k*v*v)/56)+.0001
    w=j*((i+k)*1.7+k*v)/(64*s)
    share=k/np.maximum(i+k,1)
    e=i*share*v/(8*s)
    return w,share*w+e,e


def diagnostic(a,c):
    draws=a["draws"]
    n=np.stack([(draws==k).sum(1) for k in range(3)],1)
    h,f,m=softmax(a["pre"].astype(float),1).T
    p=np.stack([h,f,m],1)
    cond=m/(h+m)
    base=softmax(a["raw"][a["prompts"]].astype(float),1)
    b=base[:,1]
    c0=base[:,2]/(base[:,0]+base[:,2])
    d=.9*b
    refs={"A":base,"B":base+d[:,None]*[1,-1,0],
          "P":base+np.stack([d*(1-c0),-d,d*c0],1)}
    wt=np.exp(np.log(p)@COUNTS.T+LM)
    np.testing.assert_allclose(wt.sum(1),1,atol=1e-12)
    out={}
    for v,tag in ((0.,"zero"),(.3,"plus")):
        w,r,e=rewards(n,v)
        wn,rn,en=rewards(COUNTS,v)
        for key,x,ex in (("w",w,wt@wn),("rM",r,wt@rn),("e",e,wt@en),
                         ("Ry",r-cond*w,wt@rn-cond*(wt@wn))):
            out[tag+"_"+key]=x
            out[tag+"_expected_"+key]=ex
            if c["bonus"]==v:
                out[key]=x
                out["expected_"+key]=ex
    for k in ("w","rM","e","Ry"):
        out["reward_difference_"+k]=out["plus_"+k]-out["zero_"+k]
    np.testing.assert_allclose(out["zero_expected_Ry"],0,atol=2e-13)
    for key,q in refs.items():
        def score(count):
            u=.1*count*(q[:,None,:]/p[:,None,:]-1)/8
            return u-p[:,None,:]*u.sum(2,keepdims=True)
        sampled=score(n[:,None,:])[:,0]
        expected=(wt[:,:,None]*score(COUNTS[None,:,:])).sum(1)
        np.testing.assert_allclose(expected,.1*(q-p),atol=2e-13)
        for pre,t in (("",sampled),("expected_",expected)):
            for metric,x in (("KM",t[:,2]),("KF",t[:,1]),("Ky",t[:,2]+cond*t[:,1])):
                out[key+"_"+pre+metric]=x
                if c["reference"]==key:
                    out[pre+metric]=x
    for key in ("Ky","KF","KM"):
        for pre in ("","expected_"):
            for left,right in (("A","B"),("A","P"),("P","B")):
                out[left+right+"_"+pre+key]=out[left+"_"+pre+key]-out[right+"_"+pre+key]
    np.testing.assert_allclose(out["AP_expected_Ky"],.1*d*(cond-c0),atol=2e-13)
    np.testing.assert_allclose(out["AB_expected_Ky"],.1*d*cond,atol=2e-13)
    out["pooled_u"]=out["KF"]-out["w"]
    out["conditional_y"]=out["Ky"]+out["Ry"]
    out["observed_y"]=(a["reward_gradient"][:,2].astype(float)+a["kl_gradient"][:,2]
                       +cond*(a["reward_gradient"][:,1].astype(float)+a["kl_gradient"][:,1]))
    for key in ("AP_Ky","Ky","conditional_y"):
        x=out[key]
        for tag,mask in (("positive",x>0),("negative",x<0),("ties",x==0)):
            out[key+"_"+tag]=mask.astype(float)
            out[key+"_"+tag+"_sum"]=np.where(mask,x,0.)
    assert all(np.isfinite(v).all() for v in out.values())
    return out


def first(mask):
    found=np.flatnonzero(mask)
    return int(found[0]+1) if len(found) else None


def traces(a,c,masks,disp):
    n=a["draws"]
    m=(n==2).sum(1)
    f=(n==1).sum(1)
    h=8-f-m
    positive=((n==2)&(a["advantages"]>0)).sum(1)
    p=softmax(a["pre"].astype(float),1)
    train=dict(groups=np.ones(len(n)),expected_M=8*p[:,2],draws_M=m,M_groups=m>0,
               MF=(m*f)>0,MH=(m*h)>0,all_three=(m*f*h)>0,positive_draws=positive,
               positive_groups=positive>0,oracle=h,weak_pass=h+m,bonus_eligible=m,
               assigned_reward=m*c["bonus"]-1.7*f,weak_reward=.3*m-1.7*f)
    above=disp[1:,7]>=.1
    confirm=first(np.convolve(above.astype(int),np.ones(20,int),"valid")==20)
    clock=dict(cross=first(above),confirmation=None if confirm is None else confirm+19)
    stats={}
    coef=diagnostic(a,c)
    train_masks=masks["train"][0]
    ticks=marks(c)
    step=np.arange(1,len(n)+1)
    for l,r in [(0,t) for t in ticks[1:]]+list(zip(ticks[1:-1],ticks[2:])):
        within=(step>l)&(step<=r)
        tag=f"{l+1}-{r}/"
        for name,keep in train_masks.items():
            here=within & keep[a["prompts"]]
            k=tag+name+"/"
            stats.update({k+metric:float(v[here].sum()) for metric,v in train.items()})
            for label,x in (("M",m),("positive",positive)):
                t=first(here&(x>0))
                clock[k+"first_"+label]=t
                stats[k+"any_"+label]=float(t is not None)
        for key,v in coef.items():
            stats[tag+"gradient/"+key]=float(v[within].sum())
        if l==0:
            for k in ("cross","confirmation"):
                stats[tag+k]=float(clock[k] is not None and clock[k]<=r)
    return stats,clock,coef
