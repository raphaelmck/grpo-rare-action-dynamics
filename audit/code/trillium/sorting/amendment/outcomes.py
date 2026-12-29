"""Score immutable prefixes, continuous follow-up and prespecified diagnostic panels."""
import numpy as np
from analyze import streak, summarize_panel
from study import marks, probs, PANELS, ORDERS, U
from power import exact


def event(p,slot):
    first=streak(p.mean(1)>=.10)
    strict=streak(np.stack([p[:,slot==j].mean(1) for j in range(3)]).min(0)>=.50)
    return dict(T=first or len(p),established=int(first is not None),
                strict_T=strict or len(p),strict=int(strict is not None))


def fields(z):
    z=z.astype(float)
    q=probs(z,1.)
    return dict(H=q[...,0],F=q[...,1],M=q[...,2],log_MH=z[...,2]-z[...,0],
                logit_M=z[...,2]-np.logaddexp(z[...,0],z[...,1]))


def diagnostics(a,c,rows,idx,groups,cap):
    out={}
    test=[rows[i] for i in idx["test"]]
    shown=np.array([ORDERS.index(tuple(r["roles"])) for r in test])
    other=np.arange(6)[:,None]!=shown
    masks,_=groups["test"]
    for k,t in enumerate(marks(c)):
        if t>cap:
            break
        for j,name in enumerate(("held",)+PANELS):
            if j==0:
                panel, subset=a["panel"][t],test
            else:
                span=slice((j-1)*U,j*U)
                panel=a["aux"][k,span]
                subset=[rows[i] for i in idx["aux"][span]]
            values=summarize_panel(panel.astype(float),subset,c["seed"]+3)
            out.update({f"{name}_{t}_{l}":v for l,v in values.items()})
        z=a["orders"][k]
        np.testing.assert_array_equal(z[shown,np.arange(128)],a["panel"][t])
        f=fields(z)
        for label,mask in masks.items():
            if not mask.any():
                continue
            for key,v in f.items():
                out[f"balanced_{label}_{t}_{key}"]=v[:,mask].mean()
                out[f"other5_{label}_{t}_{key}"]=v[other & mask[None,:]].mean()
            out[f"range_{label}_{t}"]=np.ptp(f["M"][:,mask],axis=0).mean()
        for letter in range(3):
            use=np.array(ORDERS)[:,2]==letter
            out[f"balanced_{t}_M_at_{letter}"]=f["M"][use].mean()
    return out


def evaluate(a,c,rows,idx,groups,cap):
    assert cap in (c["primary"],c["steps"])
    z=a["panel"][:cap+1].astype(float)
    f=fields(z)
    logp=z-np.logaddexp.reduce(z,axis=-1,keepdims=True)
    f["KL"]=((logp-logp[0])*np.exp(logp)).sum(-1)
    g=a["draws"][:cap]
    p=probs(a["pre"][:cap],1)
    prompts=a["prompts"][:cap]
    early=12 if c["technical"] else 600
    mixed=(g==2).any(1)&(g!=2).any(1)
    discovered=np.flatnonzero(mixed)
    out=dict(discovery=int(bool(len(discovered))),
             discovery_T=discovered[0]+1 if len(discovered) else cap,
             E=8*p[:early,2].sum(), observed600=(g[:early]==2).sum(),
             train_correct=(g==0).mean(),train_false_pass=(g==2).mean(),train_pass=(g!=1).mean(),
             avg_M=f["M"][1:].mean(), total_expected=8*p[:,2].sum(),
             train_misses=(g==2).sum())
    masks,slot=groups["test"]
    out.update(event(f["M"][1:],slot))
    for t in marks(c)[1:]:
        if t<=cap:
            out[f"incidence_{t}"]=int(out["established"] and out["T"]<=t)
    # Store every trajectory (including update zero), using the original display strata.
    curves={}
    u=np.random.default_rng(c["seed"]+3).random((128,8))
    terminal=(u[:,:,None]>=probs(z[-1],1).cumsum(1)[:,None,:2]).sum(2)
    for label,mask in masks.items():
        if not mask.any():
            continue
        for name,value in f.items():
            curve=value[:,mask].mean(1)
            curves[label+"_"+name]=curve
            for t in marks(c):
                if t<=cap:
                    out[f"display_{label}_{t}_{name}"]=curve[t]
        out[f"display_{label}_avg_M"]=curves[label+"_M"][1:].mean()
        out[f"display_{label}_terminal_pass"]=1-curves[label+"_F"][-1]
        # With one accepted wrong choice, H=oracle correctness and M=bonus error.
        for j in range(3):
            part=mask & (slot==j)
            if part.any():
                curves[f"{label}_M_at_{j}"]=f["M"][:,part].mean(1)
        out[f"display_{label}_sampled_correct"]=(terminal[mask]==0).mean()
        out[f"display_{label}_sampled_pass"]=(terminal[mask]!=1).mean()
        out[f"display_{label}_sampled_exploit"]=(terminal[mask]==2).mean()
        hit=streak(curves[label+"_M"][1:]>=.10)
        out[f"display_{label}_T"]=hit or cap
        out[f"display_{label}_established"]=int(hit is not None)
        if all((mask & (slot==j)).any() for j in range(3)):
            for k,v in event(f["M"][1:,mask],slot[mask]).items():
                out[f"display_{label}_{k}"]=v
    for label,mask in groups["train"][0].items():
        selected=mask[prompts]
        for k,values in (("draws",np.ones(cap)),("expected",8*p[:,2]),
                         ("observed",(g==2).sum(1)),("correct",(g==0).sum(1))):
            line=np.r_[0,np.cumsum(selected*values)]
            curves[f"train_{label}_{k}"]=line
            out[f"train_{label}_{k}"]=line[-1]
            out[f"early_{label}_{k}"]=line[early]
    out.update(diagnostics(a,c,rows,idx,groups,cap))
    assert np.isfinite(list(out.values())).all()
    return {k:float(v) for k,v in out.items()},curves


def decisions(x,y):
    # x = A, y = B (or D). Positive d means earlier in A.
    d=np.array([b["T"]-a["T"] for a,b in zip(x,y)])
    w,l=int(sum(d>0)),int(sum(d<0))
    p=exact(w,l)
    direction=w>l and p<=.05
    magnitude=bool(d.mean()>=200)
    gain=np.array([a["E"]-b["E"] for a,b in zip(x,y)])
    counts=[sum(a["established"]==i and b["established"]==j for a,b in zip(x,y))
            for i,j in [(1,0),(0,1),(1,1),(0,0)]]
    loo=(d.sum()-d)/(len(d)-1)
    return dict(wins=w,losses=l,ties=len(d)-w-l,sign_p=p,directional=direction,
                reverse=w<l and p<=.05,magnitude=magnitude,original_joint=direction and magnitude,
                mean_saving=d.mean(),median_saving=np.median(d),
                sensitivity={str(k):bool(d.mean()>=k) for k in (50,100,150,200,300,400)},
                leave_one_out=[loo.min(),loo.max()],pair_counts=counts,
                mcnemar=exact(*counts[:2]),exposure_wins=int(sum(gain>0)),
                preservation=bool(sum(gain>0)>=21 and gain.mean()>0))


def compare(x,y,technical=False):
    n=len(x)
    assert n==len(y)==(2 if technical else 30)
    keys=list(x[0])
    assert all(set(r)==set(keys) for r in x+y)
    a,b=(np.array([[r[k] for k in keys] for r in arm]) for arm in (x,y))
    count=100000
    samples=np.random.default_rng(2612254).integers(0,n,(count,n))
    weights=np.stack([(samples==j).sum(1) for j in range(n)],axis=1)/n
    result=decisions(x,y)
    result["direction_effect"]=(result["wins"]-result["losses"])/n
    result["direction_interval"]=np.quantile(
        weights @ np.sign(b[:,keys.index("T")]-a[:,keys.index("T")]),[.025,.975]).tolist()
    t=keys.index("T")
    ratios=(weights @ b[:,t]) / (weights @ a[:,t])
    result["ratio_B_or_D_over_A"]=[b[:,t].mean()/a[:,t].mean(),*np.quantile(ratios,[.025,.975])]
    result["restricted_means"]=[[arm[:,t].mean(),*np.quantile(weights @ arm[:,t],[.025,.975])]
                                 for arm in (a,b)]
    d=a-b
    for j,key in enumerate(keys):
        if key=="T" or key.endswith("_T"):
            d[:,j]*=-1
    # Keep peak RAM bounded. Identical bootstrap draws across every summary.
    interval=np.concatenate([np.quantile(weights @ d[:,j:j+32],[.025,.975],axis=0)
                             for j in range(0,len(keys),32)],axis=1)
    result["details"]={k:[a[:,j].mean(),b[:,j].mean(),d[:,j].mean(),*interval[:,j],
                          np.median(d[:,j]),int(sum(d[:,j]>0)),int(sum(d[:,j]==0)),int(sum(d[:,j]<0))]
                       for j,k in enumerate(keys)}
    return result
