"""Separate scalar verification of the private, technical-only readouts."""
import csv
import gzip
import json
from pathlib import Path
import math
import sys
import numpy as np


def coord(z):
    h,f,m=[math.exp(float(v)) for v in z]
    s=h+f+m
    return dict(MH=math.log(m/h),FH=math.log(f/h),MF=math.log(m/f),M=m/s,H=h/s,F=f/s,
                U=(m+f)/s,share=m/(m+f),center=math.log(m/math.sqrt(f*h)))


def scalar(z):
    vals=[coord(row) for row in z]
    return {k:math.fsum(item[k] for item in vals)/len(vals) for k in vals[0]}


def reference(row,arm):
    p=coord(row)
    if arm=="A":
        return [p["H"],p["F"],p["M"]]
    if arm=="B":
        return [p["H"]+.9*p["F"],.1*p["F"],p["M"]]
    assert arm=="P"
    # The M/H odds must be preserved within the non-F pool, distinct from M/U.
    c=p["M"]/(p["M"]+p["H"])
    return [(1-.1*p["F"])*(1-c),.1*p["F"],(1-.1*p["F"])*c]


def selftest():
    v=np.log([.8,.15,.05])
    q=reference(v,"P")
    np.testing.assert_allclose(q,[.8*.985/.85,.015,.05*.985/.85],atol=1e-14)
    assert abs(q[2]/q[0]-.05/.8)<1e-14
    assert abs(coord(v)["share"]-.25)<1e-14


def verify(roots,out):
    selftest()
    expected=["A+","B+","A0","B0","P0"]
    result=json.loads((out/"analysis.json").read_text())
    assert result["technical"] is True and result["arms"]==expected
    assert all(result["tests"][k]["decision"]=="unscored" for k in ("A0-B0","A0-P0"))
    blocks=json.loads((out/"blocks.json").read_text())
    observed=[]
    comparisons=0
    for j,root in enumerate(roots):
        references=[]
        per=[]
        for k,name in enumerate(expected):
            i=(4*j+k) if k<4 else 120+j
            with np.load(root/f"{i}.npz") as r:
                c=json.loads(r["meta"].item())["config"]
                assert c["technical"] is True and c["arm"]==name and c["seed"]==2730001+10*j
                refs=r["refs"].astype(float)
                references.append(refs)
                for q,v in zip(refs,r["raw"],strict=True):
                    target=reference(v,name[0])
                    assert all(abs(q0-math.log(q1))<=2e-6 for q0,q1 in zip(q,target))
                panel=r["panel"]
                order=r["orders"]
                start=scalar(panel[0])
                for n,t in enumerate((0,19,48,96)):
                    v=scalar(panel[t])
                    balanced=scalar(order[n].reshape(-1,3))
                    for metric in v:
                        for tag,value in (("level/display",v[metric]),("level/balanced",balanced[metric]),
                                          ("change/display",v[metric]-start[metric])):
                            x=blocks[name][f"{tag}/all/{t}/{metric}"][j]
                            assert abs(x-value)<1e-11
                            comparisons+=1
                per.append(scalar(panel[48]))
        observed.append(per)
        a,b,_,_,p=references
        assert np.array_equal(b[:,1],p[:,1]) and (p[:,2]>a[:,2]).all()
        assert abs((a[:,2]-a[:,0])-(p[:,2]-p[:,0])).max()<=2e-6
    fields=0
    with gzip.open(out/"paired.csv.gz","rt") as fp:
        for record in csv.DictReader(fp):
            if not record["field"].startswith("level/display/all/48/"):
                continue
            key=record["field"].split("/")[-1]
            if key not in observed[0][0]:
                continue
            a,b,c,d,p=[sum(block[k][key] for block in observed)/len(observed) for k in range(5)]
            truth={"A0-B0":c-d,"A0-P0":c-p,"P0-B0":p-d,"A+-B+":a-b,
                   "A+-A0":a-c,"B+-B0":b-d,"interaction":(a-c)-(b-d),
                   "reference_mean":.5*(a+c-b-d),"bonus_mean":.5*(a+b-c-d)}
            if record["cell"] in truth:
                fields+=1
                assert abs(float(record["mean"])-truth[record["cell"]])<1e-11
    assert fields==81 and comparisons==1080
    print("PASS 1080 scalar coordinate, balance and change comparisons, 81 paired effects,",
          "2560 references, five cells and two unscored technical gates")


if __name__=="__main__":
    assert __debug__ and sys.argv[1]=="technical-only" and len(sys.argv)==5
    verify([Path(v) for v in sys.argv[2:4]],Path(sys.argv[4]))
