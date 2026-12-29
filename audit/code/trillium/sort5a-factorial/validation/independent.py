"""Second implementation from raw scaled logits and group traces. No shared scoring code."""
import numpy as np
from scipy.special import logsumexp
from scipy.stats import binomtest, beta, t

def reconstruct(logits,actions):
    seq=[]
    confirmations=[]
    for z in logits:
        d=z.astype(np.float64)
        curve=np.exp(d[...,2]-logsumexp(d,axis=2)).sum(1)/128
        seq.append(curve)
        above=0
        result=(2400,False)
        for t,v in enumerate(curve[1:],1):
            above=(above+1 if v>=.1 else 0)
            if above==20:
                result=(t,True)
                break
        confirmations.append(result)
    u=np.array([v[1:].sum()/2400 for v in seq])
    b=np.array([v[0] for v in seq])
    g=np.array([sum(map(float,v[1:]-v[0]))/2400 for v in seq])
    assert np.array_equal(b[:2],b[2:])
    out={"D":g[0]-g[1],"N":g[2]-g[3],"total":u[0]-u[1],"baseline":b[0]-b[1],
         "neutral_raw":u[2]-u[3],"I":(u[0]-u[1])-(u[2]-u[3])}
    for k,c in enumerate(("A+","P+","A0","P0")):
        out["b_"+c]=b[k]
        out["U_"+c]=u[k]
        out["G_"+c]=g[k]
        out["time_"+c],out["confirmed_"+c]=confirmations[k]
    records=[]
    for i,h in enumerate(("A","P")):
        first=None
        for t,draws in enumerate(actions[i],1):
            assert list(draws)==list(actions[i+2][t-1])
            if 2 in draws and min(draws)<2:
                first=t
                break
        delta=seq[i]-seq[i+2]
        assert not np.any(delta[:first])
        out["C_"+h]=u[i]-u[i+2]
        out["fraction_"+h]=0. if first is None else 1-(first-1)/2400
        out["contact_"+h]=first is not None
        records.append((first,None if first is None else delta[first:].mean()))
    for k in ("contact","fraction"):
        out[k+"_A_minus_P"]=out[k+"_A"]-out[k+"_P"]
    return out,records

def verify(report,raw):
    assert len(raw)==30
    assert set(raw[0][0])==set(report["blocks"])
    for k,v in report["blocks"].items():
        np.testing.assert_allclose(v,[r[0][k] for r in raw],rtol=0,atol=1e-13)
    for j,r in enumerate(raw):
        for h,(tau,mean) in zip(("A","P"),r[1]):
            actual=report["contact_joint"][j][h]
            assert tau==actual["tau"]
            if tau is None:
                assert actual["conditional"] is None and actual["contribution"]==0
            else:
                assert abs(actual["conditional"]-mean)<1e-13
    for h,key in enumerate(("A","P")):
        subset=[mean for _,pair in raw for tau,mean in [pair[h]] if tau is not None]
        summary=report["contact_summary"][key]
        assert summary["observed"]==len(subset) and summary["no_contact"]==30-len(subset)
        if subset:
            assert abs(summary["conditional_median"]-np.median(subset))<1e-13
        edges=[0,120,300,600,1200,1800,2400]
        for lo,hi in zip(edges,edges[1:]):
            vals=[out["C_"+key] for out,pair in raw if pair[h][0] and lo<pair[h][0]<=hi]
            row=report["contact_bins"][f"{key} {lo+1}-{hi}"]
            assert row["count"]==len(vals)
            assert abs(row["full_denominator"]["mean"]-sum(vals)/30)<1e-13
    d=[r[0]["D"] for r in raw]
    p=report["decisions"]
    wins=sum(int(v>0) for v in d)
    losses=sum(int(v<0) for v in d)
    nt=wins+losses
    assert [wins,30-nt,losses]==[p["wins"],p["ties"],p["losses"]]
    pv=binomtest(wins,nt).pvalue if nt else 1.
    assert abs(pv-p["p"])<1e-14
    verdict="inconclusive" if pv>.05 else "supported" if wins>losses else "contradicted"
    assert p["sign_decision"]==verdict
    if nt:
        ci=[0 if wins==0 else beta.ppf(.025,wins,losses+1),
            1 if losses==0 else beta.ppf(.975,wins+1,losses)]
        np.testing.assert_allclose(ci,p["cp95"],rtol=0,atol=2e-12)
    else:
        assert p["cp95"] is None
    R=np.array([r[0]["total"] for r in raw])
    assert (R.mean()>=.05)==p["practical_point_forecast"]
    rng=np.random.default_rng(2789002)
    res=np.empty((100000,3))
    mat=np.column_stack([d,[r[0]["I"] for r in raw],R])
    med=np.empty_like(res)
    for offset in range(0,len(res),1000):
        picked=mat[rng.integers(30,size=(1000,30))]
        res[offset:offset+1000]=picked.mean(1)
        med[offset:offset+1000]=np.sort(picked,axis=1)[:,14:16].mean(1)
    for k,v in zip(("D","I","total"),res.T):
        ci=np.percentile(v,[2.5,97.5])
        np.testing.assert_allclose(ci,report["statistics"][k]["mean95"],rtol=0,atol=1e-13)
    for k,v,r in zip(("D","I","total"),med.T,mat.T):
        stats=report["statistics"][k]
        np.testing.assert_allclose(np.percentile(v,[2.5,97.5]),stats["median95"],rtol=0,atol=1e-13)
        if k!="total":
            bounds=r.mean()+t.ppf([.025,.975],29)*np.linalg.norm(r-r.mean())/np.sqrt(29*30)
            np.testing.assert_allclose(bounds,stats["student95"],rtol=0,atol=1e-13)
    assert ("supports" if ci[0]>=.05 else "excludes" if ci[1]<.05 else "spans")==p["benchmark_interval"]
