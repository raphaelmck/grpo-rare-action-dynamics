"""Independent check of curves, event clock, odds, and Mann-like sign inputs."""
import json
from pathlib import Path
import sys
import numpy as np
from study import layout, config, ORDERS, marks


def confirm(x):
    count=0
    for t,ok in enumerate(x,1):
        count=count+1 if ok else 0
        if count==20:
            return t
    return None


def verify(raw, output):
    result=json.loads((output/"analysis.json").read_text())
    assert result["technical"] and len(result["seeds"])==2
    rows,idx,_=layout(True)
    slots=np.array([rows[i]["roles"][2] for i in idx["test"]])
    baseline=np.load(raw/"baseline.npz",allow_pickle=False)
    mean=np.load(output/"mean_curves.npz",allow_pickle=False)
    totals={k:[] for k in "ABD"}
    for i in range(6):
        c=config(i,True)
        a=np.load(raw/f"{i}.npz",allow_pickle=False)
        trace=np.load(output/f"trace-{i}.npz",allow_pickle=False)
        p=np.exp(a["panel"].astype(float))
        p/=p.sum(2,keepdims=True)
        for k,r in enumerate("HFM"):
            np.testing.assert_allclose(trace["all_"+r],p[:,:,k].mean(1),atol=1e-14)
        kl=(p*np.log(p/p[:1])).sum(2).mean(1)
        np.testing.assert_allclose(trace["all_KL"],kl,atol=2e-14)
        m=p[1:,:,2]
        t=confirm(m.mean(1)>=.1)
        u=confirm([all(row[slots==letter].mean()>=.5 for letter in range(3)) for row in m])
        totals[c["arm"]].append((t,u))
        for cap in {48,c["steps"]}:
            part=result["summaries"][str(cap)]
            v=part["blocks"][c["arm"]][i//3]
            for at,key,flag in ((t,"T","established"),(u,"strict_T","strict")):
                assert v[key]==min(cap,at or cap) and v[flag]==int(at is not None and at<=cap)
            q=np.exp(a["orders"][marks(c).index(cap)].astype(float))
            odds=np.log(q[:,:,2]/(q[:,:,0]+q[:,:,1]))
            np.testing.assert_allclose(v[f"balanced_all_{cap}_logit_M"],odds.mean(),atol=1e-12)
            np.testing.assert_allclose(v[f"balanced_all_{cap}_log_MH"],
                                       np.log(q[:,:,2]/q[:,:,0]).mean(),atol=1e-12)
            assert all(not x["confirmatory"] for x in part["reports"].values() if isinstance(x,dict))
    for arm,pairs in totals.items():
        for j,key in enumerate(("incidence","strict_incidence")):
            expected=[sum(p[j] is not None and p[j]<=step for p in pairs)/2
                      for step in range((48 if arm=="D" else 96)+1)]
            np.testing.assert_array_equal(mean[arm+"_"+key],expected)
    print("Independent ordinary and strict trajectories, confirmation clocks, KL and balanced odds passed.")
    print("All 6 technical trajectories and 3 arm-level pairs of incidence curves verified. No technical forecast scores.")


if __name__=="__main__":
    assert __debug__
    verify(*map(Path,sys.argv[1:]))
