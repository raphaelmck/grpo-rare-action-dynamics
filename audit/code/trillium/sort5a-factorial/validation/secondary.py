"""Panel-level readouts and censoring-aware event contrasts. All times one-based."""
import numpy as np
from scipy.special import log_softmax
from tracecheck import probs

COORD=("H","F","M","pass","wrong","share","MH","FH","MF","center")
AUX=("unfiltered","rotate1","rotate2","two_short","equal")
def coordinates(z):
    h,f,m=np.moveaxis(log_softmax(z.astype(float),axis=-1),-1,0)
    out=np.stack([np.exp(h),np.exp(f),np.exp(m),np.exp(h)+np.exp(m),np.exp(f)+np.exp(m),
                  np.exp(m-np.logaddexp(f,m)),m-h,f-h,m-f,m-(h+f)/2],-1)
    np.testing.assert_allclose(out[...,6],out[...,7]+out[...,8],rtol=0,atol=2e-12)
    np.testing.assert_allclose(out[...,0]+out[...,4],1.,rtol=0,atol=2e-12)
    return out

def panels(trace,masks,selected):
    # masks are bound once to the frozen BASE panels, never derived from children.
    marks=trace["marks"]
    disp=coordinates(trace["panel"])
    orders=coordinates(trace["orders"])
    aux=coordinates(trace["aux"]).reshape(len(marks),5,384,len(COORD))
    assert selected.shape==(128,) and (selected>=0).all() and (selected<6).all()
    assert set(masks)=={"all","letter","item","smallest","other","rare"}
    assert masks["rare"].sum()==32
    assert masks["all"].all()
    assert (masks["letter"]^masks["item"]).all() and (masks["smallest"]^masks["other"]).all()
    grid={}
    for label,mask in masks.items():
        assert mask.dtype==np.bool_ and mask.shape==(128,) and mask.any()
        grid["display/"+label]=disp[marks][:,mask].mean(1)
        grid["balanced/"+label]=orders[:,:,mask].mean((1,2))
    other=np.arange(6)[:,None]!=selected[None,:]
    grid["unseen"]=orders[:,other].mean(1)
    for k,name in enumerate(("ABC","ACB","BAC","BCA","CAB","CBA")):
        grid["order/"+name]=orders[:,k].mean(1)
    for k,name in enumerate(AUX):
        grid["control/"+name]=aux[:,k].mean(1)
    return disp.mean(1),grid

def events(trace):
    n=len(trace["draws"])
    g=trace["draws"]
    m=(g==2).sum(1)
    pos=((g==2)&(trace["advantages"]>0)).sum(1)
    hm=(m>0)&(g==0).any(1)
    fm=(m>0)&(g==1).any(1)
    crossing=probs(trace["panel"][1:])[:,:,2].mean(1)>=.1
    confirm=np.zeros(n,dtype=bool)
    if n>=20:
        confirm[19:]=np.lib.stride_tricks.sliding_window_view(crossing,20).all(1)
    counts=dict(exposure=8*probs(trace["pre"])[:,2],samples=m,positive=pos,mixed=(m>0)&(m<8),
                HM=hm,FM=fm)
    cumulative={k:np.cumsum(v) for k,v in counts.items()}
    when={}
    for name,hit in dict(any_M=m>0,mixed=counts["mixed"],HM=hm,positive=pos>0,
                         crossing=crossing,confirmed=confirm).items():
        when[name]=(int(hit.argmax())+1,True) if hit.any() else (n,False)
    return cumulative,when

def timesummary(paths,horizon=2400):
    """30 x 4 x (time,event). Never infer event status from capped time."""
    a=np.asarray(paths,dtype=int)
    assert a.shape==(30,4,2) and np.isin(a[:,:,1],[0,1]).all()
    t,e=a[:,:,0],a[:,:,1].astype(bool)
    assert ((t>0)&(t<=horizon)).all() and (t[~e]==horizon).all()
    cdf=((t[:,:,None]<=np.arange(horizon+1))&e[:,:,None]).mean(0)
    np.testing.assert_allclose((1-cdf[:,:-1]).sum(1),t.mean(0),atol=1e-10)
    q={str(p):[int((v>=p).argmax()) if v[-1]>=p else None for v in cdf] for p in (.25,.5,.75)}
    pairs={}
    for i,j,name in ((0,1,"A+ vs P+"),(2,3,"A0 vs P0"),(0,2,"A+ vs A0"),(1,3,"P+ vs P0")):
        savings=t[:,j]-t[:,i]
        pairs[name]=dict(savings=savings,incidence=e[:,i].astype(int)-e[:,j],
                         both=int((e[:,i]&e[:,j]).sum()),neither=int((~e[:,i]&~e[:,j]).sum()),
                         focal_only=int((e[:,i]&~e[:,j]).sum()),other_only=int((~e[:,i]&e[:,j]).sum()),
                         wins=int((savings>0).sum()),ties=int((savings==0).sum()),losses=int((savings<0).sum()))
    return dict(cdf=cdf,survival=1-cdf,restricted=t.mean(0),quantiles=q,pairs=pairs)

def factorial_curves(curves):
    """Keep blocks intact. Axis order is block, cell, time, optional coordinate."""
    assert curves.shape[:2]==(30,4)
    gains=curves-curves[:,:,:1]
    d=gains[:,0]-gains[:,1]
    n=gains[:,2]-gains[:,3]
    ca=curves[:,0]-curves[:,2]
    cp=curves[:,1]-curves[:,3]
    np.testing.assert_allclose(d-n,ca-cp,atol=1e-12,rtol=0)
    return dict(D=d,N=n,C_A=ca,C_P=cp,I=ca-cp,R=curves[:,0]-curves[:,1])
