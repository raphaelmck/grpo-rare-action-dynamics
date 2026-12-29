"""Fail closed on inventory, paired initialization, references, gradients and replay."""
import json
from pathlib import Path
import numpy as np
from study import SCHEMA, FROZEN, marks, sha, digest, probs, REWARDS
from design import validate_refs
from pilot import schedule


def check_trace(a,c,control,expected):
    n = c["primary"] if control else c["steps"]
    points = 1 if control else len(marks(c))
    shapes = dict(panel=(n+1,128,3),aux=(points,1920,3),orders=(points,6,128,3),
                  raw=(256,3),refs=(256,3),pre=(n,3),draws=(n,8),advantages=(n,8),
                  kl_gradient=(n,3),reward_gradient=(n,3),prompts=(n,),times=(n,2))
    assert set(a)==set(shapes)
    for k,shape in shapes.items():
        dtype = np.int64 if k in ("draws","prompts") else np.float64 if k=="times" else np.float32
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
    validate_refs(a["raw"],a["refs"],c)
    p=probs(a["pre"],1)
    g=(np.array(u)[:,:,None]>=p.cumsum(1)[:,None,:2]).sum(2)
    np.testing.assert_array_equal(g,a["draws"])
    rewards=np.array(REWARDS)[g]
    adv=(rewards-rewards.mean(1,keepdims=True))/(rewards.std(1,ddof=1,keepdims=True)+1e-4)
    adv[np.ptp(rewards,axis=1)==0]=0
    np.testing.assert_allclose(a["advantages"],adv,atol=4e-6,rtol=2e-5)
    # Independent score-function derivative, without GPU scatter operations.
    basis=np.eye(3)[g]-p[:,None,:]
    weights=c["kappa"]*(np.exp(a["refs"][prompts].astype(float))/p-1)
    sampled=np.take_along_axis(weights,g,axis=1)
    errors={}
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
    return a,m,record,errors


def invariant(a,m,repeat,m2):
    n=m["config"]["primary"]
    for k in ("init","rng","tokens","config","data","inputs"):
        assert m[k]==m2[k],k
    assert m["snapshots"][str(n)]==m2["snapshots"][str(n)]
    for k in ("panel","pre","prompts","draws","reward_gradient","kl_gradient","advantages",
              "refs","raw","orders","aux"):
        np.testing.assert_array_equal(a[k][:len(repeat[k])],repeat[k],err_msg=k)
