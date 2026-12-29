"""Design diagnostics, no ML code. Reads only prior neutral states on Trillium.
No continuation stream, model, scoring data or new trajectory is generated.
"""
from pathlib import Path
import math
import csv
import hashlib
import sys
import numpy as np
from scipy.special import softmax
from scipy.stats import binom, binomtest, t, nct
from scipy.optimize import brentq

N,T,R=30,2400,50000
SEED=87136551
CRIT=t.ppf(.975,N-1)
def positive(w,n):
    return w>n//2 and binomtest(w,n,.5).pvalue<=.05
LIMITS=np.array([next((w for w in range(n+1) if positive(w,n)),n+1)
                 for n in range(N+1)])

def table(folder,name,rows):
    with (folder/(name+".csv")).open("x",newline="") as f:
        out=csv.DictWriter(f,fieldnames=rows[0].keys())
        out.writeheader()
        out.writerows(rows)

def power(d):
    return nct.sf(CRIT,N-1,math.sqrt(N)*d)
def variance_grid(folder):
    d80=brentq(lambda d:power(d)-.8,0,2)
    rows=[]
    for sd in (.10,.2192,.2479):
        for sn in (.001,.05,.15):
            for r in (-.5,0,.5,.9):
                si=math.sqrt(sd**2+sn**2-2*r*sd*sn)
                rows.append(dict(sd_D=sd,sd_N=sn,rho=r,sd_I=si,half=CRIT*si/math.sqrt(N),
                                 mde80=d80*si,p05=power(.05/si),p10=power(.10/si),p15=power(.15/si)))
    table(folder,"variance",rows)
    rows=[]
    for n in range(1,31):
        w=LIMITS[n]
        rows.append(dict(non_ties=n,need=w,p65=binom.sf(w-1,n,.65),
                         p75=binom.sf(w-1,n,.75),p85=binom.sf(w-1,n,.85)))
    table(folder,"sign",rows)

def states(folder):
    assert hashlib.sha256((folder/"private.sha256").read_bytes()).hexdigest()=="607d557c0a9edd0d2719124b8981478f96dd50fdf12c4316c9172e2c07e64674"
    files={f:h for h,f in (s.split() for s in (folder/"private.sha256").read_text().splitlines())}
    def z(k,shape):
        fn="archive/"+k+"-600.npz"
        path=folder/fn
        assert hashlib.sha256(path.read_bytes()).hexdigest()==files["./"+fn]
        with np.load(path,allow_pickle=False) as g:
            logits=g["logits"]
        assert logits.shape==(30,3,shape,3) and np.isfinite(logits).all()
        return softmax(logits[:,[0,2]].astype(float),-1)[...,2]
    base=z("state1/test",128).mean(-1)
    train=z("assessment/train",256)
    assert base.max()<.1
    h,r=joint(train)
    assert np.isclose(h[:,0].mean(),.004707482621457496,atol=1e-14)
    assert np.isclose(h[:,1].mean(),.0022439301473129144,atol=1e-14)
    assert np.isclose((base[:,0]-base[:,1]).mean(),.00028857,atol=1e-7)
    return base,h,r

def joint(m):
    # First group containing M and another action. No change on all-M.
    a,b=m[:,0],m[:,1]
    h=(1-(1-m)**8-m**8).mean(2)
    no=((1-np.maximum(a,b))**8+np.minimum(a,b)**8+abs(a-b)**8).mean(1)
    # Columns: A only, P only, both, neither.
    r=np.column_stack([1-no-h[:,1],1-no-h[:,0],h.sum(1)+no-1,no])
    assert np.min(r)>-1e-13
    np.testing.assert_allclose(r.sum(1),1)
    return h,r

def first(rng,h,r):
    # Analytic common-uniform first-event coupling. After a single-arm hit
    # future uniforms are independent of that event and the other clock restarts.
    shape=(R,N)
    either=1-r[:,3]
    when=rng.geometric(either,shape)
    label=rng.random(shape)*either
    delay=rng.geometric(h[:,0],shape)
    a=when+(label>=r[:,0])*(label<r[:,0]+r[:,1])*delay
    p=when+(label<r[:,0])*rng.geometric(h[:,1],shape)
    for k,f in enumerate((a,p)):
        assert abs(np.mean(f<=300)-(1-(1-h[:,k])**300).mean())<.003
    return a,p

def pass_sign(x):
    win=(x>0).sum(1)
    nt=win+(x<0).sum(1)
    return win>=LIMITS[nt]
def pass_mean(x):
    return x.mean(1)>CRIT*x.std(1,ddof=1)/math.sqrt(N)

def scenarios(folder,base,h,r):
    # Toy endpoint distributions only. No prompts, future seeds, optimizer or
    # trajectory simulation. Success can be delayed, absent, or right-censored.
    rng=np.random.default_rng(SEED)
    a0,p0=first(rng,h,r)
    # Equalization after 120 updates. If onset has not occurred, both
    # event opportunities use a common pooled hazard and common shocks.
    pooled=120+rng.geometric(h.mean(1),(R,N))
    a1,p1=[np.where(x<=120,x,pooled) for x in (a0,p0)]
    lower=first(rng,h*.1,r*[.1,.1,.1,.1]+[0,0,0,.9])
    both=rng.random((R,N))<.5
    other=rng.random((R,N))<.5
    la=rng.integers(300,1501,(R,N))
    lp=rng.integers(300,1501,(R,N))
    rows=[]
    for name,(fa,fp),l1,l2,qa,qp in (
        ("fixed_300",(a0,p0),300,300,True,True),
        ("fixed_900",(a0,p0),900,900,True,True),
        ("fixed_1500",(a0,p0),1500,1500,True,True),
        ("common_lag",(a0,p0),la,la,True,True),
        ("independent_lags",(a0,p0),la,lp,True,True),
        ("shared_response_half",(a0,p0),900,900,both,both),
        ("independent_response_half",(a0,p0),900,900,both,other),
        ("equalize_after120",(a1,p1),900,900,True,True),
        ("thinned90",lower,900,900,True,True),
        ("identical_clocks",(a0,a0),900,900,True,True)):
        # An illustrative 50-point sustained uplift from update F+lag.
        # Counts stay integer so onset ties are exactly tied in the simulation.
        d1=np.maximum(T+1-fa-l1,0)*qa
        d2=np.maximum(T+1-fp-l2,0)*qp
        i=(d1-d2)*(.5/T)
        test=pass_sign(i)
        mean_pass=pass_mean(i)
        for neutral in ("constant","converge"):
            # Retain parent baseline or instantly move both neutral levels
            # to the same within-block midpoint from the first update.
            n=0. if neutral=="constant" else base[:,1]-base[:,0]
            d=i+n
            primary=pass_sign(d)
            raw=d+base[:,0]-base[:,1]
            rows.append(dict(scenario=name,neutral=neutral,mean_D=d.mean(),mean_I=i.mean(),
                sd_I=i.std(1,ddof=1).mean(),mean_I_mcse=i.mean(1).std(ddof=1)/math.sqrt(R),
                never_A=(fa>T).mean(),never_P=(fp>T).mean(),no_response_A=(d1==0).mean(),
                no_response_P=(d2==0).mean(),joint_unconfirmed=((d1<20)&(d2<20)).mean(),
                I_wins=(i>0).mean(),I_ties=(i==0).mean(),I_losses=(i<0).mean(),
                D_pass=primary.mean(),I_sign=test.mean(),I_t=mean_pass.mean(),
                joint_sign=(primary&test).mean(),joint_t=(primary&mean_pass).mean(),
                raw_mean_5=(raw.mean(1)>=.05).mean(),
                primary_but_not_5=(primary&(raw.mean(1)<.05)).mean()))
    table(folder,"scenarios",rows)
    # Reproduce the already reported frozen discovery comparison independently.
    ca=np.minimum(a0,T)
    cp=np.minimum(p0,T)
    assert abs((ca<cp).mean()-.5433572)<.003
    assert abs((ca==cp).mean()-.3635621)<.003
    assert abs(pass_sign(cp-ca).mean()-.9149601)<.01

def main(src,dest):
    assert __debug__
    base,h,r=states(src)
    variance_grid(dest)
    scenarios(dest,base,h,r)
    print("PASS original state hashes, all 30 blocks, marginal and coupled discovery checks")
if __name__=="__main__":
    main(*map(Path,sys.argv[1:]))
