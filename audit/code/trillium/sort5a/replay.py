"""Fail closed on inventory, paired initialization, references, gradients and replay."""
import json
from pathlib import Path
import numpy as np
from study import SCHEMA, FROZEN, marks, sha, digest, probs, REWARDS
import random
import hashlib
from study import ARMS, config, indices, layout, ORDERS, groups
from scipy.special import log_softmax


def schedule(seed,n):
    x,y=random.Random(seed+1),random.Random(seed+2)
    return [x.randrange(256) for _ in range(n)],[[y.random() for _ in range(8)] for _ in range(n)]


def validate_refs(z,ref,c):
    lp=log_softmax(z.astype(float),axis=-1)
    orig=lp.copy()
    if c["arm"].startswith("P"):
        # Independently normalize the two remaining actions conditional on not F.
        lp[:,1]+=np.log(.1)
        lp[:,[0,2]]=log_softmax(orig[:,[0,2]],axis=-1)+np.log1p(-np.exp(lp[:,1:2]))
        assert (ref[:,2]>orig[:,2]).all()
    elif c["arm"].startswith("B"):
        lp[:,0]=np.logaddexp(orig[:,0],orig[:,1]+np.log(.9))
        lp[:,1]+=np.log(.1)
    np.testing.assert_allclose(ref,lp,rtol=0,atol=2e-6)
    return float(np.max(abs(ref-lp)))



def check_trace(a,c,control,expected):
    n = c["primary"] if control else c["steps"]
    points = 1 if control else len(marks(c))
    shapes = dict(panel=(n+1,128,3),aux=(points,1920,3),orders=(points,6,128,3),
                  assigned=(3,),uniforms=(n,8),raw=(256,3),refs=(256,3),pre=(n,3),draws=(n,8),advantages=(n,8),
                  kl_gradient=(n,3),reward_gradient=(n,3),prompts=(n,),times=(n,2))
    assert set(a)==set(shapes)
    for k,shape in shapes.items():
        dtype = np.int64 if k in ("draws","prompts") else np.float64 if k in ("times","uniforms") else np.float32
        assert a[k].shape==shape and a[k].dtype==dtype and np.isfinite(a[k]).all(),k
    assert (a["times"]>=0).all() and (a["times"][:,0]>0).all()
    for k,ref in (("raw","train"),("panel","test"),("orders","orders"),("aux","aux")):
        v=expected[ref]
        if k=="orders":
            v=v[:,-128:]
        np.testing.assert_array_equal(a[k] if k=="raw" else a[k][0], v/2.)
    prompts,u=schedule(c["seed"],n)
    np.testing.assert_array_equal(prompts,a["prompts"])
    np.testing.assert_array_equal(a["pre"][0],a["raw"][prompts[0]])
    err=validate_refs(a["raw"],a["refs"],c)
    np.testing.assert_array_equal(a["uniforms"],u)
    p=probs(a["pre"],1)
    g=(np.array(u)[:,:,None]>=p.cumsum(1)[:,None,:2]).sum(2)
    np.testing.assert_array_equal(g,a["draws"])
    values=np.array([0.,-1.7,.3 if c["arm"] in ("A+","B+") else 0.])
    np.testing.assert_array_equal(a["assigned"],values.astype(np.float32))
    rewards=values[g]
    hm=(g!=1).all(axis=1) & (values[2]==0)
    assert not a["advantages"][hm].any() and not a["reward_gradient"][hm].any()
    adv=(rewards-rewards.mean(1,keepdims=True))/(rewards.std(1,ddof=1,keepdims=True)+1e-4)
    adv[np.ptp(rewards,axis=1)==0]=0
    np.testing.assert_allclose(a["advantages"],adv,atol=4e-6,rtol=2e-5)
    # Independent score-function derivative, without GPU scatter operations.
    basis=np.eye(3)[g]-p[:,None,:]
    weights=c["kappa"]*(np.exp(a["refs"][prompts].astype(float))/p-1)
    sampled=np.take_along_axis(weights,g,axis=1)
    errors=dict(reference=err,ties=int(hm.sum()),mixed_ties=int((hm & (g==2).any(1) & (g==0).any(1)).sum()),
                advantage=float(np.max(abs(adv-a["advantages"]))))
    for k,w in (("reward_gradient",adv),("kl_gradient",sampled)):
        pred=(basis*w[:,:,None]).mean(1)
        np.testing.assert_allclose(a[k],pred,atol=5e-6,rtol=5e-5)
        errors[k]=float(np.max(abs(pred-a[k])))
    return errors


def receipt(root,c,control,manifest,data,expected):
    key=("repeat-" if control else "")+str(c["index"])
    record=json.loads((root/(key+".json")).read_text())
    path=root/(key+".npz")
    assert record["file"]==path.name and sha(path)==record["sha256"]
    assert path.stat().st_size==record["size"] and record["peak_bytes"]>0
    assert record["seconds"]>record["write_seconds"]>0
    with np.load(path,allow_pickle=False) as archive:
        a=dict(archive)
    m=json.loads(a.pop("meta").item())
    assert record["metadata"]==m and m["schema"]==SCHEMA and m["config"]==c
    assert m["control"]==control and m["data"]==data and m["tokens"]==expected["prefix"]
    assert m["inputs"]==(sha(root/"baseline.npz") if c["technical"] else list(FROZEN))
    end=c["primary"] if control else c["steps"]
    assert set(m["snapshots"])=={str(c["primary"]),str(end)}
    e=m["environment"]
    assert e["source"]==manifest and "H100" in e["device"] and e["capability"]==[9,0]
    assert e["model"]=="62fd3e59e0b4b3571ebc6cfe2a81aea2630d27992a17d359f24ae8040fe50889"
    assert e["installed"]=="99aff6bbb94d31637df2ddb6e68f0729edb243cbfb19bb817f4e7dde15f28cc0"
    assert e["torch"].startswith("2.14.1") and e["cuda"]=="13.2"
    assert e["packages"]==dict(transformers="5.24.1+computecanada",peft="0.21.3+computecanada",
                              numpy="2.4.2+computecanada",torch="2.14.1+computecanada")
    assert e["scheduler"]["SLURM_JOB_ID"] and e["node"] and e["driver"]
    assert e["node"].split(".")[0] in e["scheduler"]["SLURM_JOB_NODELIST"]
    if c["technical"]:
        assert e["scheduler"]["SLURM_JOB_ID"]==root.name
    assert abs(record["core_seconds"]-a["times"][:,0].sum())<1e-5
    assert abs(record["diagnostic_seconds"]-a["times"][:,1].sum())<1e-5
    errors=check_trace(a,c,control,expected)
    adapter=json.loads((root/(key+".adapter.json")).read_text())
    target=root/(key+".adapter.npz")
    assert adapter["trajectory"]==record["sha256"] and adapter["file"]==target.name
    assert sha(target)==adapter["sha256"]
    hd=hashlib.sha256()
    size=0
    with np.load(target,allow_pickle=False) as f:
        assert len(f.files)==adapter["tensors"] and len(set(f.files))==len(f.files)
        for k in f.files:
            v=f[k]
            assert v.dtype==np.float32 and np.isfinite(v).all()
            size+=v.size
            hd.update(v.tobytes())
    assert size==1605632 and hd.hexdigest()==m["final"]
    assert all(len(v)==64 for v in m["snapshots"].values())
    timing=json.loads((root/(key+".timing.json")).read_text())
    assert timing["reload_checked"]==c["technical"]
    assert timing["through_export"]>record["seconds"] and timing["export"]>0
    record.update(timing)
    return a,m,record,errors


def invariant(a,m,repeat,m2):
    n=m["config"]["primary"]
    for k in ("init","rng","tokens","config","data","inputs"):
        assert m[k]==m2[k],k
    assert m["snapshots"][str(n)]==m2["snapshots"][str(n)]
    for k in ("panel","pre","assigned","uniforms","prompts","draws","reward_gradient","kl_gradient","advantages",
              "refs","raw","orders","aux"):
        np.testing.assert_array_equal(a[k][:len(repeat[k])],repeat[k],err_msg=k)


def paired(block):
    assert list(block)==list(ARMS)
    a=block["A+"][0]
    for v,m in block.values():
        for key in ("init","rng","tokens","data","inputs"):
            assert block["A+"][1][key]==m[key]
        for key in ("raw","prompts","uniforms"):
            np.testing.assert_array_equal(a[key],v[key])
        for key in ("panel","aux","orders"):
            np.testing.assert_array_equal(a[key][0],v[key][0])
        if m["config"]["arm"]!="P0":
            np.testing.assert_array_equal(a["refs"][:,2],v["refs"][:,2])
    lengths=[]
    for arm in "AB":
        plus,neutral=block[arm+"+"][0],block[arm+"0"][0]
        np.testing.assert_array_equal(plus["refs"],neutral["refs"])
        count=(plus["draws"]==2).sum(1)
        mixed=np.flatnonzero((count>0)&(count<8))
        t=int(mixed[0]) if len(mixed) else len(count)
        for key in ("pre","draws","panel","kl_gradient"):
            np.testing.assert_array_equal(plus[key][:t+1],neutral[key][:t+1])
        for key in ("advantages","reward_gradient"):
            np.testing.assert_array_equal(plus[key][:t],neutral[key][:t])
        lengths.append(t)
    p=block["P0"][0]["refs"]
    np.testing.assert_array_equal(p[:,1],block["B0"][0]["refs"][:,1])
    assert np.all(p[:,2]>a["refs"][:,2])
    def odds(ref):
        return ref[:,2].astype(float)-ref[:,0]
    diff=float(abs(odds(p)-odds(a["refs"])).max())
    assert diff<=2e-6
    return diff,lengths


def load_block(root,j,manifest,technical=True,inputs=None):
    rows,idx,expected=layout(technical,inputs)
    if technical:
        with np.load(root/"baseline.npz",allow_pickle=False) as f:
            expected=dict(f)
        expected["prefix"]=expected["prefix"].item()
    assert expected["width"]==119 and list(expected["letters"])==[32,33,34]
    data=digest(rows)
    block={}
    runs=[]
    selected=[ORDERS.index(tuple(rows[i]["roles"])) for i in idx["test"]]
    for i in indices(j):
        c=config(i,technical)
        a,m,r,e=receipt(root,c,False,manifest,data,expected)
        assert m["config"]["block"]==j
        np.testing.assert_array_equal(a["orders"][:,selected,np.arange(128)],a["panel"][marks(c)])
        block[c["arm"]]=(a,m)
        runs.append((r,e))
    if technical:
        u,v,r,e=receipt(root,c,True,manifest,data,expected)
        invariant(a,m,u,v)
        runs.append((r,e))
    odds_err,lengths=paired(block)
    masks=groups(rows,idx,expected["orders"])
    if not technical:
        assert [masks[k][0]["rare"].sum() for k in ("train","test")]==[54,32]
    return block,runs,odds_err,lengths,masks,np.array(selected),expected
