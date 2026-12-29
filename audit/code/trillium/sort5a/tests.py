"""Independent CPU fixtures only. Does not instantiate any neural model."""
import sys
import random
from pathlib import Path
from math import log,exp,comb
import tempfile
import gzip
import json
import csv
import numpy as np
from scipy.special import softmax
from figures import plot
import inference, collect, replay, study, readouts
from study import ARMS, config

def fail(f,*args):
    try:
        f(*args)
    except (AssertionError, PermissionError, ValueError, KeyError):
        return
    raise AssertionError(f"did not reject {f}")


def signs():
    def v(w,l):
        return np.r_[np.ones(w),-np.ones(l),np.zeros(30-w-l)]
    for w,l,gated in ((21,9,True),(20,10,False),(0,0,False),(15,5,True),(9,21,False)):
        for w2,l2 in ((21,9),(0,0),(9,21),(20,10)):
            a={k:np.zeros(30) for k in ARMS}
            a["B0"]=-v(w,l)
            a["P0"]=-v(w2,l2)
            result=inference.decisions(a)
            for k,x,y in (("A0-B0",w,l),("A0-P0",w2,l2)):
                exact=min(1.,2*sum(comb(x+y,i) for i in range(min(x,y)+1))/2**(x+y))
                r=result[k]
                assert abs(r["p"]-exact)<1e-14 and r["ties"]==30-x-y
            sec=result["A0-P0"]
            assert sec["status"]==("confirmatory secondary" if gated else "descriptive")
            assert (sec["decision"]=="unscored")== (not gated)
            if gated:
                assert sec["decision"]==("supported" if w2==21 else "contradicted" if l2==21 else "inconclusive")
    fail(inference.decisions,{k:np.ones(30) for k in ARMS[:-1]})
    fail(collect.process,[],Path("unused"),False)
    print("PASS exact p values, both gates, ties, reverse, missing P, locked CLI")


def scalar(row):
    h,f,m=[exp(float(v)) for v in row]
    h,f,m=[v/(h+f+m) for v in (h,f,m)]
    return [log(m/h),log(f/h),log(m/f),log(m),log(f),log(h),
            log(m)-.5*(log(f)+log(h)),m,f,h,f+m,m/(f+m),log((m+f)/h),log(m/(m+f)),h+m]


def synthetic(c,selected):
    rng=np.random.default_rng(42)
    n=c["steps"]
    orders=rng.normal(size=(4,6,128,3)).astype("f")
    panel=rng.normal(size=(n+1,128,3)).astype("f")
    panel[study.marks(c)]=orders[:,selected,np.arange(128)]
    z=rng.normal(size=(256,3)).astype("f")
    pre=rng.normal(size=(n,3)).astype("f")
    prompts,u=replay.schedule(c["seed"],n)
    pre[0]=z[prompts[0]]
    p=softmax(pre.astype(float),axis=1)
    g=(np.array(u)[:,:,None]>=p.cumsum(1)[:,None,:2]).sum(2)
    q=softmax(z.astype(float),axis=1)
    for row in q:
        if c["arm"]=="P0":
            row[0]*=(1-.1*row[1])/(row[0]+row[2])
            row[1]*=.1
            row[2]=1-row[0]-row[1]
        if c["arm"].startswith("B"):
            row[0]+=.9*row[1]
            row[1]*=.1
    r=np.array([0.,-1.7,c["bonus"]])
    adv=r[g]
    adv=(adv-adv.mean(1)[:,None])/(adv.std(1,ddof=1)[:,None]+.0001)
    adv[np.ptp(r[g],axis=1)==0]=0
    rg=np.zeros_like(pre,dtype=float)
    kg=rg.copy()
    for t in range(n):
        for j,k in enumerate(g[t]):
            s=np.eye(3)[k]-p[t]
            rg[t]+=adv[t,j]*s/8
            kg[t]+=.1*(q[prompts[t],k]/p[t,k]-1)*s/8
    return dict(raw=z,refs=np.log(q).astype("f"),orders=orders,panel=panel,pre=pre,
                aux=rng.normal(size=(4,1920,3)).astype("f"),draws=g,advantages=adv.astype("f"),
                assigned=r.astype("f"),prompts=np.array(prompts),uniforms=np.array(u),
                times=np.ones((n,2)),reward_gradient=rg.astype("f"),kl_gradient=kg.astype("f"))


def trace_cases():
    selected=np.arange(128)%6
    m={"all":np.ones(128,bool),"rare":np.arange(128)<32}
    masks={"test":(m,np.arange(128)%3),"train":({"all":np.ones(256,bool),"rare":np.arange(256)<54},None)}
    for i in study.indices(0):
        c=config(i)
        a=synthetic(c,selected)
        expected=dict(train=a["raw"]*2,test=a["panel"][0]*2,orders=a["orders"][0]*2,aux=a["aux"][0]*2)
        replay.check_trace(a,c,False,expected)
        metrics,clock,coef,disp=collect.flatten(a,c,masks,selected)
        assert np.isclose(metrics["level/display/all/300/MH"],disp[300,0])
        assert metrics["train/1-600/all/groups"]==600
        for slot,t in enumerate(study.marks(c)):
            expected_order=np.mean([scalar(z) for v in a["orders"][slot] for z in v[:32]],axis=0)
            expected_display=np.mean([scalar(z) for z in a["panel"][t]],axis=0)
            for j,k in enumerate(readouts.COORD):
                np.testing.assert_allclose(metrics[f"level/balanced/rare/{t}/{k}"],expected_order[j],atol=1e-12)
                np.testing.assert_allclose(metrics[f"level/display/all/{t}/{k}"],expected_display[j],atol=1e-12)
        np.testing.assert_allclose(coef["rM"],a["reward_gradient"][:,2],atol=2e-7)
        np.testing.assert_allclose(coef["KF"],a["kl_gradient"][:,1],atol=2e-7)
        np.testing.assert_allclose(coef["conditional_y"],coef["observed_y"],atol=2e-7)
        # Independent ordered enumeration of all draws for one conditional state.
        from itertools import product
        p=softmax(a["pre"][22].astype(float))
        ordered=np.array(list(product(range(3),repeat=8)))
        prob=p[ordered].prod(1)
        rewards=np.array([0.,-1.7,c["bonus"]])[ordered]
        adv=(rewards-rewards.mean(1)[:,None])/(rewards.std(1,ddof=1)[:,None]+.0001)
        adv[np.ptp(rewards,axis=1)==0]=0
        for role,metric,sgn in ((2,"rM",1),(1,"w",-1)):
            truth=sgn*(prob@((adv*(ordered==role)).mean(1)))
            np.testing.assert_allclose(truth,coef["expected_"+metric][22],atol=1e-13)
        p0=softmax(a["raw"][a["prompts"]].astype(float),1)
        pc=softmax(a["pre"].astype(float),1)
        x=pc[:,2]/(pc[:,0]+pc[:,2])
        y=p0[:,2]/(p0[:,0]+p0[:,2])
        hi=(a["draws"]==0).sum(1)
        mi=(a["draws"]==2).sum(1)
        ap=.09*p0[:,1]/8*(x*(1-y)*hi/pc[:,0]-(1-x)*y*mi/pc[:,2])
        np.testing.assert_allclose(ap,coef["AP_Ky"],atol=1e-13)
        before=metrics["level/display/all/300/MH"]
        a["panel"][301:]+=np.array([-2.,1.,3.])
        a["orders"][-1]+=np.array([-2.,1.,3.])
        assert collect.flatten(a,c,masks,selected)[0]["level/display/all/300/MH"]==before
        for field in ("draws","advantages","uniforms","assigned","refs","reward_gradient","kl_gradient","prompts"):
            bad={**a,field:a[field].copy()}
            bad[field].flat[0]+=1
            fail(replay.check_trace,bad,c,False,expected)
    print("PASS all cells, 600-tick fixtures, probability panels, count expectations, AP asymmetry, prefix invariance, 40 corruptions")


def end_to_end():
    rng=np.random.default_rng(123)
    z=rng.normal(size=(5,30,4,3))
    # Primary exactly tied, secondary alone strongly positive.
    z[3,:,2]=z[2,:,2]
    z[4,:,2]=z[2,:,2]-[0,0,1]
    obs=readouts.coordinates(z)
    curves={k:np.zeros((30,601,len(readouts.COORD))) for k in ARMS}
    values={}
    ticks=study.marks(config(0))
    key="level/display/all/300/"
    for j,k in enumerate(ARMS):
        curves[k][:,ticks]=obs[j]
        values[k]={key+name:obs[j,:,2,i] for i,name in enumerate(readouts.COORD[:2]+["M"]) }
        values[k][key+"M"]=obs[j,:,2,7]
        values[k]["change/display/all/300/M"]=obs[j,:,2,7]-obs[j,:,0,7]
    with tempfile.TemporaryDirectory() as d:
        result=collect.aggregate(values,curves,ticks,Path(d),False)
        assert result["arms"]==list(ARMS)
        assert result["tests"]["A0-P0"]["status"]=="descriptive"
        assert result["tests"]["A0-P0"]["wins"]==30
        with gzip.open(Path(d)/"paired.csv.gz","rt") as f:
            report={(r["field"],r["cell"]):r for r in csv.DictReader(f)}
    ix=np.random.default_rng(2719002).integers(0,30,(100000,30))
    for k,j in ((key+"M",7),("change/display/all/300/M",7),(key+"MH",0),(key+"FH",1)):
        vec=np.array([[scalar(x[2])[j]-(scalar(x[0])[j] if k.startswith("change") else 0)
                       for x in arm] for arm in z])
        a,b,c,d,p=vec
        for tag,v in {"A+-B+":a-b,"A0-B0":c-d,"A0-P0":c-p,"P0-B0":p-d,"A+-A0":a-c,
                      "B+-B0":b-d,"interaction":(a-c)-(b-d),"reference_mean":(a+c-b-d)/2,
                      "bonus_mean":(a+b-c-d)/2}.items():
            record=report[k,tag]
            np.testing.assert_allclose(float(record["mean"]),v.mean(),atol=1e-13)
            if j==7:
                np.testing.assert_allclose(float(record["mean_pp"]),v.mean()*100,atol=1e-11)
        v=a-b-c+d
        truth=v[ix]
        record=report[k,"interaction"]
        for pre,fn in (("mean",np.mean),("median",np.median)):
            np.testing.assert_allclose([float(record[pre+s]) for s in ("_lo","_hi")],
                                       np.percentile(fn(truth,axis=1),[2.5,97.5]),atol=1e-12)
    print("PASS 30-block collector, all factorial effects, P0-B0, level and change, 100000 shared resamples, closed P gate")


def short_collection():
    # Entire reporting path on short, artificial arrays. No GPU receipts are simulated.
    rows,idx,_=study.layout(True)
    selected=np.array([study.ORDERS.index(tuple(rows[j]["roles"])) for j in idx["test"]])
    values={k:{} for k in ARMS}
    curves={k:[] for k in ARMS}
    for block in (0,1):
        paired={}
        for i in study.indices(block):
            c=config(i,True)
            k=c["arm"]
            a=synthetic(c,selected)
            masks=study.groups(rows,idx,a["orders"][0]*2.)
            metrics,clock,coef,disp=collect.flatten(a,c,masks,selected)
            paired[k]=(a,dict(init=0,rng=0,tokens=0,data=0,inputs=0,config=c))
            for name,val in metrics.items():
                values[k].setdefault(name,[]).append(val)
            curves[k].append(disp)
        replay.paired(paired)
        paired["P0"][0]["refs"][0,1]+=.01
        fail(replay.paired,paired)
    with tempfile.TemporaryDirectory() as d:
        dest=Path(d)
        result=collect.aggregate(values,{k:np.stack(v) for k,v in curves.items()},
                                 study.marks(c),dest,True)
        assert result["tests"]["A0-P0"]["decision"]=="unscored"
        plot(dest)
        assert (dest/"curves.pdf").stat().st_size>10000
        assert (dest/"paired.csv.gz").stat().st_size>10000
    print("PASS both short blocks, matched pairing, P reference corruption, reports and trajectories")


if __name__=="__main__":
    assert __debug__
    signs()
    trace_cases()
    end_to_end()
    short_collection()
