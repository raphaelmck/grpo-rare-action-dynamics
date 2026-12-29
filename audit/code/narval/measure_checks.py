"""Additional readouts and independent checks. Never change prospective gates."""
import csv
import gzip
import json
from pathlib import Path
import tarfile
import numpy as np
from summarize_measure import ROOT,SEED,CELLS,dump,matrices
from measure_estimators import ratio,summary
from measure_math import IND,KEYS,N,MIX

def rows(path):
    with path.open() as f:
        return list(csv.DictReader(f))


def extra(path):
    out=path.parent
    idx=np.random.default_rng(SEED).integers(0,20,(100000,20))
    baselines=[]
    for study in ("anchor","copyanchor"):
        with tarfile.open(ROOT/("narval-"+study+"1")/(study+"-data.tar.gz"),"r|gz") as prev:
            for member in prev:
                if member.name=="results/0/prompts.json":
                    baselines.append(json.load(prev.extractfile(member)))
                    break
    signed,ratio_rows,measurements,blocks,realized,check=[],[],[],[],[],[]
    with tarfile.open(path,"r:") as tar:
        for i in range(80):
            root=f"results/{i}/"
            def read(name): return json.loads(gzip.decompress(tar.extractfile(root+name+".json.gz").read()))
            assert json.load(tar.extractfile(root+"prompts.json"))==baselines[i%4//2]
            p=read("parent")
            history=p["history"]
            conf=p["config"]
            j=conf["block"]
            cell=CELLS[i%4]
            marks=[]
            for rec in history:
                t=rec["step"]
                mixed=0<rec["natural"].count(2)<8
                if not (mixed or t in (200,400,600)): continue
                z=read(f"probe-{t}")
                b=z["branches"]
                meta=dict(seed=conf["seed"],arm=cell,t=t,prompt=z["prompt"],letter=z["letter"])
                def step(high,low):
                    return np.subtract(b[high]["post"],b[low]["post"])
                if mixed:
                    r=step("real","realminus")
                    val=dict(**meta,coefficient=b["real"]["reward"][1],count=z["actual"])
                    val.update(dict(zip(KEYS,r)))
                    val.update(same_train_y=r[13],same_eval_y=r[16],different_train_y=r[19],different_eval_y=r[22])
                    realized.append(val)
                if t not in (200,400,600): continue
                d={}
                for tag,h,l in (("pure","M","minusM"),("Q","M","H"),("flag","F"+cell[-1],"minusF"),
                               ("reference","FA","FB"),("composition","FM","FMminus")):
                    v=step(h,l)
                    np.testing.assert_array_equal(z["contrasts"][tag]["value"],v)
                    # Independently use post values, including sign, letter and transfer controls.
                    for label,a in zip(("local","train","eval","same_train","same_eval","diff_train","diff_eval"),
                                       (1,4,7,13,16,19,22)):
                        d[tag+"_"+label]=v[a]
                    d[tag+"_m"]=v[8]
                    d[tag+"_four"]=b[h]["chunk4"][1]-b[l]["chunk4"][1]
                    d[tag+"_batch_abs"]=abs(v[7]-d[tag+"_four"])
                    d[tag+"_disagree"]=float(v[7]*d[tag+"_four"]<0)
                    d[tag+"_raw_eval"]=z["contrasts"][tag]["raw"][7]
                    d[tag+"_fixed_eval"]=z["contrasts"][tag]["parts"][0][7]
                d["dilution_gap"]=d["pure_eval"]-d["composition_eval"]
                d["Q_minus_pure"]=d["Q_eval"]-d["pure_eval"]
                for metric in ("raw","fixed"):
                    g=z["geometry"][metric]
                    norm=g["bb"]-g["ab"]**2/g["aa"]
                    np.testing.assert_allclose(norm,g["ee"],rtol=2e-10)
                    d[metric+"_den"]=norm
                    for label,k in (("eval",7),("train",4)):
                        pred=g["lb"][k]-g["ab"]/g["aa"]*g["la"][k]
                        np.testing.assert_allclose(pred,g["le"][k],rtol=1e-8,atol=1e-6)
                        d[metric+"_"+label]=pred
                d["bb"]=z["geometry"]["raw"]["bb"]
                d["reference_dF"]=b["FA"]["coef"][0]-b["FB"]["coef"][0]
                d["reference_normalized"]=d["reference_raw_eval"]/d["reference_dF"]
                d["pure_recon_rel"]=b["M"]["grad_rel"]
                d["pure_recon_y"]=b["M"]["recon_proj_err"][7]-b["minusM"]["recon_proj_err"][7]
                for item in z["subsample"]:
                    signed.append(dict(**meta,**{k:str(v) for k,v in item.items()}))
                marks.append(d)
                measurements.append(dict(**meta,**d))
            assert len(marks)==3
            blocks.append({k:np.mean([r[k] for r in marks]) for k in marks[0]})
            check.append(dict(index=i,job=p["job"],peak=p["peak"],elapsed=p["elapsed"]))
    assert len(set(q["job"] for q in check))==80
    dump(out,"performance",check)
    dump(out,"signed_targets",signed)
    dump(out,"realized_mixed",realized)
    dump(out,"batch_checks",measurements)
    dump(out,"additional_stats",matrices(blocks,list(blocks[0]),idx))
    for num,den in (("fixed_eval","fixed_den"),("fixed_train","fixed_den"),
                    ("raw_eval","raw_den"),("raw_train","raw_den"),
                    ("Q_eval","Q_local"),("Q_train","Q_local"),("Q_four","Q_local"),
                    ("pure_train","pure_local"),("pure_eval","pure_local"),("pure_four","pure_local")):
        for j,tag in enumerate(CELLS):
            x,y=[np.asarray([v[k] for v in blocks[j::4]]) for k in (num,den)]
            item=ratio(x,y,idx)
            row=dict(cell=tag,num=num,den=den)
            for key in ("numerator","denominator"):
                for name in ("mean","lo","hi"):
                    row[key+"_"+name]=item[key][name]
                del item[key]
            ratio_rows.append(dict(**row,**item))
    dump(out,"transfer_ratios",ratio_rows)
    scores=json.loads((out/"scores.json").read_text())
    for name,num,den in (("R","fixed_eval","fixed_den"),("Q","Q_eval","Q_local")):
        for j,task in ((0,"max"),(2,"copy")):
            vs=blocks[j::4]
            val=sum(v[num] for v in vs)/sum(v[den] for v in vs)
            np.testing.assert_allclose(val,scores[name][task]["estimate"],rtol=1e-8)
    totals=rows(out/"totals.csv")
    for i,record in enumerate(totals):
        match=[v for v in realized if v["arm"]==record["arm"] and v["seed"]==int(record["seed"])]
        for key in KEYS:
            np.testing.assert_allclose(sum(v[key] for v in match),float(record["real_I_"+key]),atol=1e-12)
    print("Verified original panels, direct branch differences, both R and Q and",len(realized),"mixed forks")

    natural=rows(out/"natural.csv")
    paired=[]
    for i in range(80):
        data=natural[6*i:6*i+6]
        entry={}
        for field in ("local_y","train_y","eval_y","eval_m"):
            key="I_"+field
            entry["tail_se_"+field]=float(totals[i]["var_"+key])**.5
            entry["real_minus_sub_"+field]=float(totals[i]["real_"+key])-float(totals[i][key])
            entry["sub_minus_linear_"+field]=float(totals[i][key])-float(totals[i]["linear_"+key])
            entry["abs_sub_minus_linear_"+field]=sum(abs(float(s[key])-float(s["linear_"+key])) for s in data)*100
        paired.append(entry)
    dump(out,"estimator_checks",matrices(paired,list(paired[0]),idx))


if __name__=="__main__":
    extra(ROOT/"narval-measure1/measure.tar")
