"""One collector for reserved technical archives and later released study archives."""
import json
from pathlib import Path
import sys
import time
import numpy as np
from study import layout, config, groups, DRY, SEEDS, ARMS, digest, sha
from validate_archive import receipt, invariant
from outcomes import evaluate, compare


def baseline(root):
    with np.load(root/"baseline.npz",allow_pickle=False) as archive:
        return {k:archive[k].tolist() if k in ("width","letters","prefix") else archive[k]
                for k in archive.files}


def collect(root, calibration, manifest_path, dest, technical):
    if not __debug__:
        raise RuntimeError("assertions required")
    start=time.perf_counter()
    manifest=sha(manifest_path)
    rows,idx,expected=layout(technical,calibration)
    if technical:
        expected=baseline(root)
    assert expected["width"]==119 and expected["letters"]==[32,33,34]
    membership=groups(rows,idx,expected["orders"])
    n=len(DRY if technical else SEEDS)
    names={str(i) for i in range(3*n)}
    if technical:
        names.update({"baseline","repeat-0","repeat-1","repeat-2"})
    assert {p.stem for p in root.glob("*.npz")}==names
    dest.mkdir(mode=0o700,parents=True,exist_ok=False)
    h=config(0,technical)["primary"]
    blocks={h:{k:[] for k in ARMS},2*h:{k:[] for k in "AB"}}
    initials,peers,errors,runlog={}, {}, [], []
    data=digest(rows)
    curves={k:[] for k in ARMS}
    for i in range(n*3):
        c=config(i,technical)
        a,m,r,err=receipt(root,c,False,manifest,data,expected)
        assert initials.setdefault(c["seed"],m["init"])==m["init"]
        old=peers.setdefault(c["seed"],(a["refs"][:,2].copy(),a["prompts"][:h].copy(),m["rng"]))
        np.testing.assert_array_equal(old[0],a["refs"][:,2])
        np.testing.assert_array_equal(old[1],a["prompts"][:h])
        assert old[2]==m["rng"]
        errors.append(err)
        runlog.append(r)
        if technical and i<3:
            b,m2,r2,err2=receipt(root,c,True,manifest,data,expected)
            invariant(a,m,b,m2)
            errors.append(err2)
            runlog.append(r2)
        for limit in sorted({h,c["steps"]}):
            values,lines=evaluate(a,c,rows,idx,membership,limit)
            blocks[limit][c["arm"]].append(values)
            if limit==c["steps"]:
                curves[c["arm"]].append(lines)
                np.savez_compressed(dest/f"trace-{i}.npz",**lines)
    assert len(set(initials.values()))==n
    summary={}
    for limit,arms in blocks.items():
        reports={}
        for arm in list(arms)[1:]:
            r=compare(arms["A"],arms[arm],technical)
            r["confirmatory"]=bool(not technical and limit==h and arm=="B")
            if not r["confirmatory"]:
                for flag in ("directional","reverse","magnitude","original_joint","preservation"):
                    r.pop(flag)
            delta=lambda k: r["details"][k][2]
            r["direction_checks"]=dict(
                unscreened_and_rotations=all(delta(f"{name}_{limit}_M")>0
                    for name in ("unfiltered","rotate1","rotate2")),
                held_positions=all(delta(f"held_{limit}_M_at_{k}")>0 for k in "ABC"),
                short_foil=bool(delta(f"two_short_{limit}_M")>0 and
                                delta(f"two_short_{limit}_M_minus_F")>0),
                other_orders=bool(delta(f"other5_all_{limit}_M")>0),
                strict_incidence=bool(delta("strict")>0))
            reports["A_vs_"+arm]=r
        if limit==2*h:
            for arm in ("A","B"):
                late=sum(u["established"]<v["established"]
                         for u,v in zip(blocks[h][arm],arms[arm]))
                reports["late_"+arm]=int(late)
        summary[limit]=dict(blocks=arms,reports=reports)
    with (dest/"analysis.json").open("x") as f:
        json.dump(dict(technical=technical,seeds=DRY if technical else SEEDS,
                       summaries=summary),f,allow_nan=False)
    result={}
    for arm,series in curves.items():
        for key in series[0]:
            result[f"{arm}_{key}"]=np.mean([d[key] for d in series],axis=0)
        duration=len(series[0]["all_M"])-1
        events=blocks[duration][arm]
        for tag,indicator in (("","established"),("strict_","strict")):
            result[arm+"_"+tag+"incidence"]=np.mean(
                [(np.arange(duration+1)>=d[tag+"T"])*d[indicator] for d in events],axis=0)
    np.savez_compressed(dest/"mean_curves.npz",**result)
    audit=dict(technical=technical,manifest=manifest,archives=len(runlog),data=data,
               max_abs={k:max(e[k] for e in errors) for k in errors[0]},
               updates=sum(x["metadata"]["config"]["primary"] if x["metadata"]["control"]
                           else x["metadata"]["config"]["steps"] for x in runlog),
               init_blocks=len(initials),matched_control_prefixes=3 if technical else 0,
               summary_fields={str(k):len(v["A"][0]) for k,v in blocks.items()},
               analyzed_seconds=time.perf_counter()-start)
    (dest/"audit.json").write_text(json.dumps(audit,indent=2))
    print(json.dumps(audit))


if __name__=="__main__":
    if len(sys.argv)!=5 or sys.argv[1]!="technical-only":
        raise SystemExit("technical-only JOB_DIR SOURCE_MANIFEST NEW_OUTPUT_DIR")
    collect(Path(sys.argv[2]),None,Path(sys.argv[3]),Path(sys.argv[4]),True)
