"""Whole-block summaries across held-out folds and endpoints on training data."""
import csv
from pathlib import Path
import numpy as np
import sys
import json
from train import NAMES, features, metrics
from tree import load
from tasks import strings


def folds(root,task):
    results=[]
    for path in sorted(root.glob(task+"[0-9].npz")):
        d=np.load(path)
        a=json.loads(str(d["config"]))
        _,xs,r,z,h=load(a["data"])
        b,c=len(d["seeds"]),len(d["cells"])
        n=a["ntrain"]
        extra=np.array([[set(y)<=set(s) for y in strings("0123456789",len(s))]
                        for s in xs]) & (r==2)
        train=metrics(d["weights"],features(h[:n],a["rank"]),z[:n]/a["temp"],
                      r[:n],extra[:n],len(xs[0])).reshape(b,c,n,-1).mean(2)
        traj=d["reads"].mean(axis=3)
        labels=r[d["order"].T[:,:,None,None],d["draws"]]
        counts=(labels==2).sum((0,3))
        unique=len(np.unique(d["draws"][:,:,0]))
        results.append((xs[-1],traj,train,counts,unique))
    return results,d["ticks"],list(d["cells"]),d["seeds"]


def main(root,out):
    out.mkdir(exist_ok=False)
    with (out/"levels.csv").open("x") as fl,(out/"contrasts.csv").open("x") as fc, (out/"folds.csv").open("x") as ff:
        lev,con,fold=map(csv.writer,(fl,fc,ff))
        lev.writerow(["task","panel","step","cell","M_draws_per_path"]+NAMES)
        con.writerow(["task","panel","step","pair","metric","mean","median","wins","ties","losses","by_seed"])
        fold.writerow(["task","excluded","A0_unique_generated","A0-P0_M","A0-P0_MH","A0-P0_F"])
        for task in ("sort","copy","reverse"):
            if not list(root.glob(task+"[0-9].npz")):
                continue
            values,ticks,cells,seeds=folds(root,task)
            assert len(values)==4
            for name,trajectory,_,_,unique in values:
                d=(trajectory[-1,:,0]-trajectory[-1,:,1]).mean(0)
                fold.writerow([task,name,unique,d[2],d[3],d[1]])
            draws=np.mean([v[3] for v in values],axis=(0,1))
            test=np.mean([v[1] for v in values],axis=0)
            train=np.mean([v[2] for v in values],axis=0)
            for panel,t,vals in [("held",t,y) for t,y in zip(ticks,test)]+[("train",ticks[-1],train)]:
                for k,cell in enumerate(cells):
                    lev.writerow([task,panel,t,cell,draws[k] if t==ticks[-1] else ""]+list(vals[:,k].mean(0)))
                for pair in ["A0-P0","A0-B0","A+-P+","As-Ps","Af-Pf","Az-Pz","A+-A0","P+-P0","A0-As","P0-Ps"]:
                    i,j=map(cells.index,pair.split("-"))
                    diff=vals[:,i]-vals[:,j]
                    for name,v in zip(NAMES,diff.T):
                        con.writerow([task,panel,t,pair,name,v.mean(),np.median(v),sum(v>0),sum(v==0),sum(v<0)," ".join(map(str,v))])
                delta=vals[:,0]-vals[:,1]
                print(task,panel,t,"A0-P0 M, MH, F",delta.mean(0)[[2,3,1]].round(7),"wins",(delta>0).sum(0)[[2,3,1]])

if __name__=="__main__":
    main(*map(Path,sys.argv[1:]))
