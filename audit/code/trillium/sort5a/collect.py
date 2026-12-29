"""Private CPU collector. The only CLI mode in this revision is technical validation."""
import csv
import gzip
import json
import os
from pathlib import Path
import sys
import numpy as np
from study import ARMS, DRY, SEEDS, marks, config, sha
from replay import load_block
from readouts import panels, traces, COORD, identities, PROBS
from inference import Bootstrap, effects, decisions, D0, PLUS, DP

SOURCE="2dc37a29660d19449dba2dcf9d4cfc90b15a3be0d5163aad32ed04674ef34e42"


def save(path,data):
    with path.open("x") as f:
        json.dump(data,f,allow_nan=False,indent=2)


def flatten(a,c,masks,selected):
    disp,grid=panels(a,c,masks,selected)
    stats,clock,coef=traces(a,c,masks,disp)
    metrics={}
    for name,panel in grid.items():
        for tick,x in zip(marks(c),panel,strict=True):
            for prefix,v in (("level",x),("change",x-panel[0])):
                for key,val in zip(COORD,v,strict=True):
                    metrics[f"{prefix}/{name}/{tick}/{key}"]=float(val)
    for k,v in stats.items():
        metrics["train/"+k]=v
    return metrics,clock,coef,disp


def primary(values,step,technical):
    arms={k:values[k][f"level/display/all/{step}/MH"] for k in ARMS}
    return decisions(arms,technical)


def aggregate(values,curves,ticks,dest,technical):
    n=len(DRY if technical else SEEDS)
    assert set(values)==set(curves)==set(ARMS)
    keys=list(values["A+"])
    assert all(set(v)==set(keys) for v in values.values())
    assert all(len(v)==n for vs in values.values() for v in vs.values())
    assert all(np.asarray(x).shape==(n,ticks[-1]+1,len(COORD)) for x in curves.values())
    boot=Bootstrap(n)
    result=dict(technical=technical,arms=list(ARMS),blocks=n,primary_step=ticks[2],
                tests=primary(values,ticks[2],technical),joint={})
    with gzip.open(dest/"paired.csv.gz","xt") as f:
        writer=csv.writer(f)
        writer.writerow("field cell mean median sd positive tied negative mean_lo mean_hi median_lo median_hi mean_pp".split())
        for key in keys:
            vec={arm:np.asarray(values[arm][key]) for arm in ARMS}
            for label,v in {**vec,**effects(vec)}.items():
                pp=100*v.mean() if key.split("/")[-1] in PROBS and not key.startswith("train/") else ""
                writer.writerow([key,label,*boot.summary(v),pp])
    for step in ticks:
        diff=effects({k:v[:,step] for k,v in curves.items()})
        result["joint"][step]={}
        for name in (D0,PLUS,DP):
            mh,fh,_,m,f=diff[name].T[:5]
            result["joint"][step][name]=dict(both_log=int(((m>0)&(f>0)).sum()),
                both_odds=int(((mh>0)&(fh>0)).sum()),ordered=int(((fh>mh)&(mh>0)).sum()))
    totals={}
    for label,v in {**curves,**effects(curves)}.items():
        identities(v)
        totals[label]=v.mean(axis=0)
    np.savez_compressed(dest/"means.npz",metrics=COORD,**totals)
    save(dest/"analysis.json",result)
    return result


def verify(blocks,technical):
    assert len(blocks)==(2 if technical else 30)
    assert len({b[0]["A+"][1]["init"] for b in blocks})==len(blocks)
    for b in blocks:
        for key,value in blocks[0][-1].items():
            np.testing.assert_array_equal(value,b[-1][key])


def process(roots,dest,technical=True,inputs=None):
    if not __debug__ or not technical:
        raise PermissionError("science locked")
    assert len(roots)==len(DRY) and len(set(roots))==len(roots)
    blocks=[load_block(root,j,SOURCE,technical,inputs) for j,root in enumerate(roots)]
    verify(blocks,technical)
    dest.mkdir(mode=0o700,exist_ok=False)
    values={k:{} for k in ARMS}
    curves={k:[] for k in ARMS}
    clocks={}
    for block,_,_,_,masks,selected,_ in blocks:
        for name,(a,m) in block.items():
            c=m["config"]
            row,clock,coef,disp=flatten(a,c,masks,selected)
            np.savez_compressed(dest/f'{c["index"]}.coefficients.npz',**coef)
            clocks[c["index"]]=clock
            curves[name].append(disp)
            for k,v in row.items():
                values[name].setdefault(k,[]).append(v)
    curves={k:np.stack(v) for k,v in curves.items()}
    save(dest/"clocks.json",clocks)
    save(dest/"blocks.json",values)
    report=aggregate(values,curves,marks(config(0,technical)),dest,technical)
    assert report["arms"]==list(ARMS) and {D0,DP}<=report["tests"].keys()
    all_runs=[item for b in blocks for item in b[1]]
    assert all(r["metadata"]["environment"]["node"]==b[1][0][0]["metadata"]["environment"]["node"]
               for b in blocks for r,e in b[1])
    updates=sum((r["metadata"]["config"]["primary"] if r["metadata"]["control"]
                 else r["metadata"]["config"]["steps"]) for r,e in all_runs)
    assert updates==1056
    full=[r for r,e in all_runs if not r["metadata"]["control"]]
    nodes=[b[1][0][0]["metadata"]["environment"]["node"] for b in blocks]
    step=np.median([r["core_seconds"]/96 for r in full])
    mark=np.median([r["diagnostic_seconds"]/3 for r in full])
    audit=dict(technical=True,source=SOURCE,nodes=nodes,arms=list(ARMS),jobs=[r.name for r in roots],
               distinct_nodes=len(set(nodes)),trajectories=len(all_runs),full=len(full),updates=updates,
               controls=2,advantage_ties=sum(e["ties"] for _,e in all_runs),
               mixed_neutral_ties=sum(e["mixed_ties"] for _,e in all_runs),
               max_error={k:max(e[k] for _,e in all_runs) for k in ("reference","advantage","kl_gradient","reward_gradient")},
               max_conditional_log_odds=max(b[2] for b in blocks),
               seconds_per_step=step,seconds_per_mark=mark,projected_hours=(75+600*step+3*mark)*150/3600,
               full_runtime=[r["through_export"] for r in full],
               writes=sum(r["write_seconds"] for r,_ in all_runs),
               exports=sum(r["export"] for r,_ in all_runs),
               max_bytes=max(r["peak_bytes"] for r,_ in all_runs),
               bytes_on_disk=sum(p.stat().st_size for root in roots for p in root.iterdir()),
               metrics=len(values["A+"]),tests_checked=[D0,DP])
    from figures import plot
    plot(dest)
    save(dest/"audit.json",audit)
    print(json.dumps(audit,allow_nan=False))


if __name__=="__main__":
    os.umask(0o077)
    if len(sys.argv)!=5 or sys.argv[1]!="technical-only":
        raise SystemExit("technical-only JOB0 JOB1 OUTPUT")
    process([Path(x) for x in sys.argv[2:4]],Path(sys.argv[4]))
