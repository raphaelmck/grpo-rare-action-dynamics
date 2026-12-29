"""Protocol regression, independent interval checks and guard failures. CPU only."""
from pathlib import Path
import sys
import hashlib
import numpy as np
from scipy.stats import binomtest
from study import *
from production import authorize, execute, trajectory, RELEASE
from outcomes import event, decisions, compare, evaluate
from validate_archive import check_trace, invariant, receipt
from collect import baseline
from analyze import contrast, timing, score
from pilot import schedule


def denied(fn):
    try:
        fn()
    except (AssertionError, PermissionError, ValueError):
        return
    raise AssertionError("invalid input accepted")


def guards(root):
    assert RELEASE is None
    for i in range(90):
        denied(lambda: execute(config(i),None,None))
        denied(lambda: trajectory(None,None,None,config(i)))
        c=config(i)
        assert c["primary"]==2400 and c["steps"]==(2400 if c["arm"]=="D" else 4800)
        assert marks(c)[:5]==[0,120,600,1200,2400]
        a,b=schedule(c["seed"],4800)
        assert schedule(c["seed"],2400)==(a[:2400],b[:2400])
    for i in range(6):
        c=config(i,True)
        authorize(c)
        for k,v in (("seed",SEEDS[0]),("steps",2400),("scale",.9),("kappa",.02)):
            denied(lambda: authorize(dict(c,**{k:v})))
    for i in (-1,6,90,True):
        denied(lambda:config(i,True))
    assert len({seed+j for seed in (*DRY,*SEEDS,2630021) for j in range(4)})==132
    r,idx,_=layout(True)
    assert {v["id"] for v in r}==set(range(12672,12800))
    rows,idx,e=layout(False,root)
    group=groups(rows,idx,e["orders"])
    for k,target in (("train",[256,129,127,111,145,54]),("test",[128,63,65,64,64,32])):
        assert [int(m.sum()) for m in group[k][0].values()]==target
    j=Path(root)/"1644705"
    s=__import__("json").loads((j/"forward.json").read_text())["selection"]
    assert s["train"]==idx["train"] and s["test"]==idx["test"]
    np.testing.assert_array_equal(e["orders"][:,256:][np.arange(6)[np.array(s["test"])%6],
                                   np.arange(128)],e["test"])
    print("Release denied for all 90 study indices. Invalid technical configurations rejected.")
    print("Schedules identical through 2400. Input hashes, all IDs, groups and reserved boundaries verified.")


def inference():
    slots=np.arange(128)%3
    a=np.zeros((4800,128))
    a[2381:2401]=.20
    assert event(a[:2400],slots)["established"]==0 and event(a,slots)["T"]==2401
    a[2380]=.20
    assert event(a[:2400],slots)["established"]==1 and event(a,slots)["T"]==2400
    a[:]=0
    a[-20:]=.55
    assert event(a,slots)["strict_T"]==4800 and event(a,slots)["strict"]==1
    assert not event(a[:-1],slots)["established"]
    a[:,slots==0]=0
    assert not event(a,slots)["strict"]
    rng=np.random.default_rng(42)
    q=rng.dirichlet([90,4,6],(2400,128))
    q[899:932]=[.5,.1,.4]
    expected=timing(q,slots)
    assert all(v==expected[k] for k,v in event(q[:,:,2],slots).items())
    def t(v):
        return dict(T=float(v),established=int(v<2400),E=3.)
    x=[t(i+200) for i in range(30)]
    y=[t(i+260) for i in range(30)]
    r=decisions(x,y)
    assert r["directional"] and not r["magnitude"] and not r["original_joint"]
    assert decisions(y,x)["reverse"] and decisions(x,x)["sign_p"]==1.
    x=[t(200)]*4+[t(2400)]*26
    y=[t(2400)]*30
    r=decisions(x,y)
    assert r["magnitude"] and not r["directional"] and not r["original_joint"]
    x=[t(2200)]*30
    assert decisions(x,y)["original_joint"]
    for i in range(1,31):
        u=[t(1800)]*i+[t(2400)]*(30-i)
        expected=contrast(u,y)
        d=decisions(u,y)
        assert d["original_joint"]==expected["positive_timing"]
        assert d["sign_p"]==binomtest(i,i,.5).pvalue
    x=[t(i**2+300) for i in range(30)]
    y=[t(2400-17*i) for i in range(30)]
    d=compare(x,y)
    idx=np.random.default_rng(2612254).integers(0,30,(100000,30))
    u,v=(np.array([a["T"] for a in r])[idx].mean(1) for r in (x,y))
    np.testing.assert_allclose(d["details"]["T"][3:5],np.percentile(v-u,[2.5,97.5]))
    np.testing.assert_allclose(d["ratio_B_or_D_over_A"][1:],np.percentile(v/u,[2.5,97.5]))
    print("Exact cap, cross-boundary streak, joint censoring, all ties, reverse, margin-only, direction-only and joint scores verified.")
    print("Original timing/contrast parity, exact sign test and independent 100000-resample paired difference and ratio checks passed.")


def archives(root,manifest):
    rows,idx,_=layout(True)
    e=baseline(root)
    c=config(0,True)
    a,m,_,_=receipt(root,c,False,sha(manifest),digest(rows),e)
    for k in ("draws","kl_gradient","reward_gradient","advantages","refs","prompts","panel"):
        bad=a[k].copy()
        bad.flat[0]+=1
        denied(lambda:check_trace(dict(a,**{k:bad}),c,False,e))
    group=groups(rows,idx,e["orders"])
    d,lines=evaluate(a,c,rows,idx,group,48)
    b={k:v.copy() for k,v in a.items()}
    for k in ("panel","pre","draws","prompts","aux","orders"):
        b[k][{"panel":49,"orders":5,"aux":5}.get(k,48):]=0
    d2,lines2=evaluate(b,c,rows,idx,group,48)
    assert d==d2 and all(np.array_equal(lines[k],lines2[k]) for k in lines)
    print("Seven independent archive corruptions rejected. Replacing the complete late trace left every primary summary and trajectory unchanged.")


def long_clock(root):
    # No model or updates. Static technical logits only, on the full reporting grid.
    rows,idx,_=layout(True)
    e=baseline(root)
    c=dict(config(0,True),technical=False,primary=2400,steps=4800)
    ids,u=schedule(c["seed"],4800)
    raw=e["train"]/2.
    pre=raw[ids]
    draws=(np.asarray(u)[:,:,None]>=probs(pre,1).cumsum(1)[:,None,:2]).sum(2)
    a=dict(raw=raw,pre=pre,prompts=ids,draws=draws,refs=np.log(probs(raw,1)),
           panel=np.broadcast_to(e["test"]/2.,(4801,128,3)),
           aux=np.broadcast_to(e["aux"]/2.,(7,1920,3)),
           orders=np.broadcast_to(e["orders"]/2.,(7,6,128,3)))
    g=groups(rows,idx,e["orders"])
    d,lines=evaluate(a,c,rows,idx,g,2400)
    original={k:v[:2400] if k in ("pre","prompts","draws") else v for k,v in a.items()}
    original["panel"]=a["panel"][:2401]
    reference=score(original,c,rows[:384]+[None]*(N-384)+rows[384:],idx)
    assert set(reference).issubset(d)
    np.testing.assert_allclose([d[k] for k in reference],list(reference.values()),atol=1e-12)
    extended,tracks=evaluate(a,c,rows,idx,g,4800)
    for k in lines:
        np.testing.assert_array_equal(lines[k],tracks[k][:2401])
    assert extended["E"]==d["E"] and "held_4800_M" in extended and "held_4800_M" not in d
    print("Full static 4800-step technical fixture matched every original 2400-step field and every prefix curve.")


if __name__=="__main__":
    assert __debug__
    guards(Path(sys.argv[1]))
    inference()
    if len(sys.argv)>2:
        archives(Path(sys.argv[2]),Path(sys.argv[3]))
        long_clock(Path(sys.argv[2]))
