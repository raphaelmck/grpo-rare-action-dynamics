"""Receipt and trace checks. Uses only NumPy. Contact includes its post-update readout."""
import hashlib
import json
from pathlib import Path
import numpy as np

def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def exact(x,y):
    a,b=np.asarray(x),np.asarray(y)
    if a.shape!=b.shape or a.dtype!=b.dtype or a.tobytes()!=b.tobytes():
        raise ValueError("paired byte mismatch")

def probs(z):
    x=np.asarray(z,dtype=np.float64)
    e=np.exp(x-x.max(-1,keepdims=True))
    return e/e.sum(-1,keepdims=True)

def contact(g):
    n=(g==2).sum(1)
    rows=np.flatnonzero((n>0)&(n<8))
    return int(rows[0])+1 if len(rows) else None

def split_effect(x,y,tau):
    """Time zero is the parent. tau=None denotes no mixed group."""
    t=len(x)-1
    if t<1 or x.shape!=y.shape or (tau is not None and not 1<=tau<=t):
        raise ValueError("invalid timeline")
    exact(x[:tau],y[:tau])
    z=x[1:]-y[1:]
    total=float(z.mean())
    if tau is None:
        assert total==0.
        return dict(tau=None,fraction=0.,conditional=None,contribution=0.)
    fraction=(t-tau+1)/t
    conditional=float(z[tau-1:].mean())
    assert abs(total-fraction*conditional)<2e-15
    return dict(tau=int(tau),fraction=fraction,conditional=conditional,contribution=total)

def pair(a,b):
    # All scheduled streams remain common. Earliest difference allowed in reward at tau.
    for key in ("refs","raw","start","prompts","uniforms","marks"):
        exact(a[key],b[key])
    tau=contact(a["draws"])
    assert tau==contact(b["draws"])
    t=len(a["draws"])
    n=t if tau is None else tau-1
    for key in ("pre","draws","kl_weights","kl_gradient"):
        exact(a[key][:tau],b[key][:tau])
    for key in ("advantages","reward_gradient","grad_hash"):
        exact(a[key][:n],b[key][:n])
    for key in ("panel","state_hash","mom1","mom2","ticks","rng_hash"):
        exact(a[key][:n+1],b[key][:n+1])
    for key in ("orders","aux"):
        exact(a[key][a["marks"]<=n],b[key][b["marks"]<=n])
    for key in ("state_hash","mom1","mom2","rng_hash"):
        assert all(a[key][:n+1])
    assert all(a["grad_hash"][:n])
    if tau is not None:
        for key in ("advantages","reward_gradient"):
            assert np.any(a[key][n]!=b[key][n])
    return split_effect(*(probs(q["panel"])[...,2].mean(1) for q in (a,b)),tau)

def replay(a,bonus):
    g=a["draws"]
    t=len(g)
    assert a["panel"].shape==(t+1,128,3) and g.shape==(t,8)
    assert a["orders"].shape==(len(a["marks"]),6,128,3)
    assert a["aux"].shape==(len(a["marks"]),1920,3)
    assert all(np.isfinite(v).all() for v in a.values() if v.dtype.kind in "if")
    assert a["refs"].shape==a["start"].shape==(256,3)
    np.testing.assert_allclose(np.log(probs(a["raw"])),a["refs"],rtol=0,atol=2e-6)
    exact(a["start"][a["prompts"][0]],a["pre"][0])
    exact(a["ticks"],np.arange(t+1))
    u=a["uniforms"]
    assert u.shape==(t,8) and (u>=0).all() and (u<1).all()
    p=probs(a["pre"])
    exact(g,(u[:,:,None]>=p.cumsum(1)[:,None,:2]).sum(2))
    r=np.asarray([0,-1.7,.3 if bonus else 0])[g]
    z=(r-r.mean(1,keepdims=True))/(r.std(1,ddof=1,keepdims=True)+.0001)
    z[r.max(1)==r.min(1)]=0
    wt=.1*np.expm1(a["refs"][a["prompts"]].astype(float)-np.log(p))
    w=np.take_along_axis(wt,g,axis=1)
    for k,target,score in (("advantages",z,"reward_gradient"),("kl_weights",w,"kl_gradient")):
        np.testing.assert_allclose(a[k],target,atol=3e-6,rtol=2e-5)
        v=((np.eye(3)[g]-p[:,None,:])*target[:,:,None]).mean(1)
        np.testing.assert_allclose(a[score],v,atol=3e-6,rtol=3e-5)
    assert len(set(a["rng_hash"]))==1 and all(a["rng_hash"])
    return contact(g)
