"""Replay raw measurement archive and emit matched-block statistics."""
import argparse
import csv
import gzip
import hashlib
import json
from pathlib import Path
import tarfile
import numpy as np

import measurement as m
from measure_math import N, REW, IND, KEYS, MIX, counts, stats
from measure_estimators import forecast_row, predictions, reduce_state, summary, ratio

CELLS=("maxA","maxB","copyA","copyB")
CONTRASTS=[(0,1),(2,3),(0,2),(1,3)]
SEED=260123
ROOT=Path(__file__).resolve().parents[2]/"results"


def dump(out,name,rows):
    if not rows: return
    with (out/(name+".csv")).open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def archive_rows(path,technical):
    with tarfile.open(path,"r:") as arc:
        manifest=dict(r.split()[::-1] for r in arc.extractfile("manifest.sha256").read().decode().splitlines())
        frozen={"measure_estimators.py":"a853cb88714fac5453efdd91d0104e6d771fc66c18ac9c1470a97b086c2910a2",
                "summarize_measure.py":"7f6a910133be697e7cb9436ffb4fe0069329f734ece034169b41919f3fc6ed29"}
        for name,digest in manifest.items():
            src=Path(__file__).with_name(name)
            if src.exists() and not technical:
                # Two analysis files have a post-run portability fix. Pin
                # their submitted versions to commit a939e21.
                assert frozen.get(name,hashlib.sha256(src.read_bytes()).hexdigest())==digest,name
        def get(key):
            return json.loads(gzip.decompress(arc.extractfile(key).read()))
        for i in ([0,2] if technical else range(80)):
            folder=f"results/{i}/"
            r=get(folder+"parent.json.gz")
            cfg=m.config(i,technical)
            assert r["config"]==cfg and "2g.10gb" in r["gpu"]
            prompts=json.load(arc.extractfile(folder+"prompts.json"))
            steps=200 if technical else 600
            pids,uniforms=m.pilot.schedule(cfg["seed"],steps)
            assert len(r["history"])==steps
            hist=r["history"]
            ref=np.array([row["initial_probabilities"] for row in prompts])
            assert np.max(abs(np.array([rec["ref"] for rec in hist])-ref[pids]))<1.e-6
            for j,rec in enumerate(hist):
                assert (rec["step"],rec["prompt"],rec["uniform"])==(j+1,pids[j],uniforms[j])
                assert rec["letter"]==prompts[pids[j]]["role_to_letter"][2]
            p=np.array([row["p"] for row in hist])
            actual=np.array([row["natural"] for row in hist])
            np.testing.assert_array_equal(actual,(np.array(uniforms)[:,:,None]>=p.cumsum(1)[:,None,:2]).sum(2))
            q=np.array([row["ref"] for row in hist])
            if cfg["arm"]=="B":
                q[:,0]+=.9*q[:,1]
                q[:,1]*=.1
            np.testing.assert_allclose(q,[row["q"] for row in hist],rtol=3.e-6,atol=1.e-9)
            reward=np.array([0.,-1.7,.3])[actual]
            adv=(reward-reward.mean(1,keepdims=True))/(reward.std(1,keepdims=True,ddof=1)+.0001)
            kw=.1*(np.take_along_axis(q/p,actual,axis=1)-1.)
            np.testing.assert_allclose(adv,[row["advantages"] for row in hist],atol=3.e-6)
            np.testing.assert_allclose(kw,[row["kl_weights"] for row in hist],atol=3.e-6,rtol=2.e-5)
            scores=np.eye(3)[actual]-p[:,None,:]
            for u,field in ((adv,"reward_gradient"),(kw,"kl_gradient")):
                np.testing.assert_allclose((scores*u[:,:,None]).mean(1),[row[field] for row in hist],
                                           atol=3.e-6,rtol=3.e-5)
            mixed=((actual==2).any(1)&(actual!=2).any(1))
            times=[80] if technical else m.TIMES[i//4]
            fixed=[200] if technical else list(m.LANDMARKS)
            probes={}
            for t in sorted(set(times+fixed+(np.where(mixed)[0]+1).tolist())):
                z=get(folder+f"probe-{t}.json.gz")
                assert z["t"]==t and z["draws"]==actual[t-1].tolist()
                assert z["prompt"]==pids[t-1] and z["letter"]==hist[t-1]["letter"]
                assert z["mixed"]==mixed[t-1] and z["strat"]==(t in times) and z["mark"]==(t in fixed)
                np.testing.assert_array_equal(z["p"],p[t-1])
                np.testing.assert_allclose(z["q"],q[t-1],atol=1e-14)
                np.testing.assert_array_equal(z["pre"][6:9],hist[t-2]["eval"] if t>1 else r["initial"])
                post=z["branches"]["real" if mixed[t-1] else "observed"]["post"]
                np.testing.assert_array_equal(post[6:9],hist[t-1]["eval"])
                if mixed[t-1]:
                    np.testing.assert_allclose(z["realized"],np.subtract(post,z["branches"]["realminus"]["post"]))
                if t in fixed:
                    dd=z["contrasts"]
                    np.testing.assert_allclose(dd["pure"]["coef"],[0.,REW[IND[7,0,1],2]],atol=1e-13)
                    h,f,mm=p[t-1]
                    np.testing.assert_allclose(dd["reference"]["coef"],
                        .09*z["ref"][1]/8*np.array([1/f-1+7*f/h,-mm*(1/f-7/h)]),atol=1.e-13)
                probes[t]=z
            yield r,probes,p,q


def event(x):
    cnt=0
    for t,v in enumerate(x,1):
        cnt=cnt+1 if v else 0
        if cnt==20:return t
    return None


def summarize_parent(r,probes,p,q,per_step):
    cfg=r["config"]
    trace=r["history"]
    ab=CELLS[cfg["index"]%4]
    meta=dict(seed=cfg["seed"],arm=ab)
    start=len(per_step)
    for rec,pp,qq in zip(trace,p,q):
        st=stats(pp,qq)
        n=IND[tuple(np.bincount(rec["natural"],minlength=3))]
        per_step.append(dict(**meta,t=rec["step"],prompt=rec["prompt"],letter=rec["letter"],
                        n=n,w=counts(pp,qq)[0][n],**st,real_M=REW[n,2],real_F=REW[n,1],
                        sampled_M=rec["reward_gradient"][2]+rec["kl_gradient"][2],
                        sampled_F=rec["reward_gradient"][1]+rec["kl_gradient"][1],
                        sampled_draws=rec["natural"].count(2),eval_m=rec["eval"][2],
                        eval_y=rec["eval"][1],strict=min(rec["positions"])))
    sub=per_step[start:]
    out=dict(meta)
    out["steps"]=len(trace)
    for key in list(st)+["real_M","real_F","sampled_M","sampled_F","sampled_draws"]:
        out[key]=sum(v[key] for v in sub)
    out["per_draw"]=out["rM"]/out["draws"]
    out["mixed_real"]=sum(int(s["mixed"]) for s in probes.values())
    out["established"]=event(v["eval_m"]>=.1 for v in sub)
    out["strict"]=event(v["strict"]>=.5 for v in sub)
    for j,key in enumerate(("x","y","m")):
        out["delta_eval_"+key]=trace[-1]["eval"][j]-r["initial"][j]
        out["final_"+key]=trace[-1]["eval"][j]
    return out


def flatten(keys,vals):
    return {k+"_"+field:v[j] for k,v in vals.items() for j,field in enumerate(keys)}


def read_state(r,z):
    cfg=r["config"]
    row=dict(seed=cfg["seed"],arm=CELLS[cfg["index"]%4],t=z["t"],prompt=z["prompt"],letter=z["letter"])
    item=stats(np.asarray(z["p"]),np.asarray(z["q"]))
    agg=reduce_state(z,cfg["block"])
    for metric in ("draws","mixed","rM"):
        agg["I_per_"+metric]=agg["I"]/item[metric] if item[metric] else np.full(9,np.nan)
    return dict(**row,**item,**flatten(KEYS,agg))


def quality(r,z):
    def maximum(key):
        return max((abs(b[key]) for b in z["branches"].values() if key in b),default=None)
    def vmax(key):
        return max((max(map(abs,b[key])) for b in z["branches"].values() if key in b),default=None)
    return dict(index=r["config"]["index"],t=z["t"],landmark=z["mark"],random=z["strat"],
                mixed=z["mixed"],seconds=z["seconds"],peak=z["peak"],grad_rel=maximum("grad_rel"),
                grad_abs=maximum("grad_err"),proj_err=vmax("grad_proj"),step_err=maximum("step_err"),
                step_proj=vmax("step_proj_err"),recon_proj=vmax("recon_proj_err"),
                split=max((u["split_err"] for u in z.get("contrasts",{}).values()),default=None),
                chunk=z.get("chunk_rel"),forward=z.get("chunk_forward_max"),snapshot=z["snapshot"])

def aggregate(par,probes,group):
    v=dict(par)
    for key in group[0]:
        if key in ("seed","arm","t","letter","prompt"):continue
        vals=[s[key] for s in group]
        if key.startswith("var_"): v[key]=10000*sum(vals)
        elif key in ("draws","rM","mixed"): v["sub_"+key]=100*sum(vals)
        elif key.endswith(tuple(KEYS)) and not key.startswith("I_per_"):
            v[key]=100*sum(vals)
    for j,key in enumerate(KEYS):
        v["real_I_"+key]=sum(s["realized"][j] for s in probes.values() if s["mixed"])
        v["per_draw_"+key]=v["I_"+key]/v["sub_draws"]
        v["per_all_draws_"+key]=v["I_"+key]/v["draws"]
        v["per_input_"+key]=v["I_"+key]/v["sub_rM"]
        if key.startswith("eval_"):
            v["real_B_"+key]=v["delta_"+key]-v["real_I_"+key]
            v["observed_minus_est_"+key]=v["delta_"+key]-v["total_"+key]
    return v


def arm_split(natural):
    rows=[]
    for i in range(0,len(natural),12):
        for a,b in zip(natural[i:i+6],natural[i+6:i+12]):
            assert a["seed"]==b["seed"] and a["t"]==b["t"] and a["prompt"]==b["prompt"]
            for read in KEYS:
                u,v=a["draws"],b["draws"]
                x,y=a["I_"+read],b["I_"+read]
                assert u>0 and v>0
                d=.5*(x/u+y/v)*(u-v)
                s=.5*(u+v)*(x/u-y/v)
                np.testing.assert_allclose(x-y,s+d,rtol=1.e-10,atol=1.e-12)
                rows.append(dict(seed=a["seed"],task=a["arm"][:-1],t=a["t"],read=read,
                                 opportunity=100*d,response=100*s,I=100*(x-y),
                                 B=100*(a["B_"+read]-b["B_"+read]),
                                 total=100*(a["total_"+read]-b["total_"+read])))
    return rows


def matrices(records,fields,idx):
    """Report all four cells and paired within- and between-task contrasts."""
    out=[]
    for key in fields:
        a=np.array([v[key] for v in records],dtype=float).reshape(20,4)
        for j,tag in enumerate(CELLS):
            out.append(dict(field=key,comparison=tag,**summary(a[:,j],idx)))
        for i,j in CONTRASTS:
            out.append(dict(field=key,comparison=CELLS[i]+"-"+CELLS[j],**summary(a[:,i]-a[:,j],idx)))
        out.append(dict(field=key,comparison="ABmax-ABcopy",
                        **summary(a[:,0]-a[:,1]-a[:,2]+a[:,3],idx)))
    return out


def main(path,technical):
    out=path.parent
    with path.open("rb") as f:
        assert hashlib.file_digest(f,"sha256").hexdigest()==path.with_suffix(".sha256").read_text().split()[0]
    parents,allmarks,individual,steps,technical_rows,design,integrated=[],[],[],[],[],[],[]
    for r,probes,p,q in archive_rows(path,technical):
        cfg=r["config"]
        par=summarize_parent(r,probes,p,q,steps)
        parents.append(par)
        marks=[]
        random=[]
        for t,z in sorted(probes.items()):
            technical_rows.append(quality(r,z))
            if z["mark"]:
                data=forecast_row(z)
                data["temperature_scaled"]=cfg["temperature"]**2*data["raw_bb"]
                marks.append(data)
                individual.append(dict(seed=par["seed"],arm=par["arm"],step=t,**data))
            if z["strat"]:random.append(read_state(r,z))
        allmarks.append(marks)
        design.extend(random)
        if not technical: integrated.append(aggregate(par,probes,random))
    for name,rows in (("parents",parents),("parent_inputs",steps),("landmarks",individual),
                      ("precision",technical_rows),("natural",design),("totals",integrated)):
        dump(out,name,rows)
    if technical:return
    assert len(individual)==240 and len(design)==480 and len(steps)==48000
    for i in range(0,80,4):
        for a in range(1,4):
            assert all(steps[600*i+j]["prompt"]==steps[600*(i+a)+j]["prompt"] for j in range(600))
    idx=np.random.default_rng(SEED).integers(0,20,(100000,20))
    pred=predictions([allmarks[i:i+4] for i in range(0,80,4)],idx)
    (out/"scores.json").write_text(json.dumps(pred,indent=2,allow_nan=False)+"\n")
    for k,v in pred.items(): print(k,v.get("pass","diagnostic"))
    flat=[{k:np.mean([r[k] for r in marks]) for k in marks[0]} for marks in allmarks]
    interest=[k for k in flat[0] if k.endswith(("_y","_m","_F","_M")) or k.startswith(("fixed_","raw_"))
              or k in ("temperature_scaled","normalized_reference","reference_abs_adaptive","reference_abs_residual")]
    dump(out,"landmark_stats",matrices(flat,interest,idx))
    fields=[key for key in integrated[0] if key not in ("seed","arm","steps","strict","established")
            and not key.startswith("var_")]
    dump(out,"total_stats",matrices(integrated,fields,idx))
    ratios=[]
    for j,tag in enumerate(CELLS):
        for panel in KEYS:
            for num,den in (("I_","sub_draws"),("I_","draws"),("I_","sub_mixed"),("I_","sub_rM"),
                            ("real_I_","sampled_draws"),("real_I_","real_M")):
                q=ratio(np.array([v[num+panel] for v in integrated[j::4]]),
                        np.array([v[den] for v in integrated[j::4]]),idx)
                ratios.append(dict(arm=tag,read=panel,num=num,den=den,
                                   **{k:v for k,v in q.items() if k not in ("numerator","denominator")}))
    dump(out,"pooled_rates",ratios)
    split=arm_split(design)
    dump(out,"split",split)
    splits=[]
    for key in KEYS:
        for task in ("max","copy"):
            for field in ("I","B","total","opportunity","response"):
                v=np.array([r[field] for r in split if r["read"]==key and r["task"]==task]).reshape(20,6)
                splits.append(dict(task=task,read=key,field=field,**summary(v.sum(1),idx)))
    dump(out,"split_stats",splits)
    times=[]
    for t in m.LANDMARKS:
        for item in matrices([r for r in individual if r["step"]==t],
                ["pure_value_local_y","pure_value_train_y","pure_value_eval_y","pure_value_eval_m",
                 "Q_value_eval_y","reference_value_eval_y","flag_value_eval_y","raw_bb"],idx):
            times.append(dict(step=t,**item))
    dump(out,"checkpoint_stats",times)
    epochs=[]
    for start in (0,2,4):
        temp=[{k:100*(x[k]+y[k]) for k in ("draws","rM","gF","I_local_y","I_train_y",
            "I_eval_y","I_eval_m","B_eval_y","flag_eval_y","kl_eval_y")}
            for x,y in zip(design[start::6],design[start+1::6])]
        for item in matrices(temp,list(temp[0]),idx): epochs.append(dict(end=100*(start+2),**item))
    dump(out,"epoch_stats",epochs)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("archive",type=Path)
    parser.add_argument("--technical",action="store_true")
    a=parser.parse_args()
    main(a.archive,a.technical)
