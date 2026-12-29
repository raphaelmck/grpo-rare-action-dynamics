"""Independent retrospective check using a tagged draw and the seven other rewards."""
import hashlib, itertools, json, tarfile
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[2]/"results"
N, M = "anchor", "copyanchor"
SHA = ["290ab9e1a71f8169e81b31f24ed22a480da0544200952ecd4645c014edf004ef",
       "97d0d4bb3728cbf284e69721b910751fc519812a6f9e1e7f0761008fc54635c3"]
R = np.array([0.,-1.7,.3])
other = np.array(list(itertools.product(range(3), repeat=7)))
counts, multiplicity = np.unique(np.stack([(other==i).sum(1) for i in range(3)],1),
                                  axis=0, return_counts=True)
tagged = np.array([np.repeat(np.arange(3), n) for n in counts])


def reduce(rows, ref, k):
    p = np.array([r["train_probs"] for r in rows])
    q = ref[[r["prompt"] for r in rows]].copy()
    if k == 1:
        q[:,0] += .9*q[:,1]
        q[:,1] *= .1
    w = (p[:,None,:]**counts).prod(2)*multiplicity
    np.testing.assert_allclose(w.sum(1),1.,atol=1e-12,rtol=0)
    reward = []
    for i in (1,2):
        batch = R[np.column_stack((tagged,np.full(len(tagged),i)))]
        reward.append(p[:,i]*(w@((R[i]-batch.mean(1))/(batch.std(1,ddof=1)+.0001))))
    er = np.array(reward).T
    kl = (.1,.1,.01,0.)[k]*(q-p)[:,1:]
    draws = np.array([r["draws"] for r in rows])
    raw = R[draws]
    score = np.eye(3)[draws]-p[:,None,:]
    adv = (raw-raw.mean(1,keepdims=True))/(raw.std(1,ddof=1,keepdims=True)+.0001)
    weight = (.1,.1,.01,0.)[k]*(np.take_along_axis(q/p,draws,axis=1)-1)
    gradients = []
    for u,field in [(adv,"reward_gradient"),(weight,"kl_gradient")]:
        v = (score*u[:,:,None]).mean(1)
        np.testing.assert_allclose(v, [r[field] for r in rows], rtol=3e-5,atol=3e-6)
        gradients.append(v[:,1:])
    result = {"E":8*p[:,2].sum(), "reference_F":.1*q[:,1].sum(),
              "policy_F":-.1*p[:,1].sum(), "mixed":(1-(1-p[:,2])**8-p[:,2]**8).sum()}
    for key,val in zip(["reward","kl","net","sampled","innovation"],
                       [er,kl,er+kl,sum(gradients),sum(gradients)-er-kl]):
        for i,l in enumerate("FM"):
            result[key+l] = val[:,i].sum()
    return result


def check(task,sha):
    src = ROOT/("narval-"+task+"1")/(task+"-data.tar.gz")
    with src.open("rb") as f:
        assert hashlib.file_digest(f,"sha256").hexdigest()==sha
    runs, probes = [], []
    with tarfile.open(src, "r|gz") as t:
        for file in t:
            if file.name.endswith("/run.json"):
                run=json.load(t.extractfile(file))
            if not file.name.endswith("/prompts.json"):
                continue
            cfg=run["config"]
            j,k=divmod(len(runs),4)
            assert cfg["index"]==len(runs) and cfg["anchor"]=="ABCD"[k]
            ref=np.array([r["initial_probabilities"] for r in json.load(t.extractfile(file))])
            rows=run["history"][:600]
            runs.append(reduce(rows,ref,k))
            if k: continue
            for r in rows:
                if "probe" not in r: continue
                z=r["probe"]
                h,f,m=r["train_probs"]
                d=.09*ref[r["prompt"],1]/8
                direction=d*((np.eye(3)[1]-[h,f,m])/f-7*(np.eye(3)[0]-[h,f,m])/h)
                np.testing.assert_allclose(direction,np.subtract(z["A"]["kl_gradient"],z["B"]["kl_gradient"]),atol=3e-6,rtol=3e-5)
                y=np.subtract(z["A"]["after"],z["B"]["after"])[:,1].mean()
                dy=np.subtract(*z["raw"])[1]
                probes.append([direction[1],abs(direction[2]/direction[1]),dy,dy/direction[1],y])
    assert len(runs)==80 and len(probes)==60
    out={}
    for key in runs[0]:
        a,b,*_=np.array([r[key] for r in runs]).reshape(20,4).T
        out[key]=a-b
    np.testing.assert_allclose(out["reference_F"]+out["policy_F"],out["klF"],atol=1e-12)
    np.testing.assert_allclose(out["klM"],-.1*out["E"]/8,atol=1e-12)
    v=np.asarray(probes)
    out["normalized_probe"]=v[:,3].reshape(20,3).mean(1)
    print(task,"probe mean (dF, abs(dM/dF), raw, raw/dF, Adam)",v.mean(0).tolist())
    print("max abs(dM/dF)",v[:,1].max(),"medians",np.median(v,0).tolist())
    return out


if __name__=="__main__":
    vals=[check(task,sha) for task,sha in zip([N,M],SHA)]
    rng=np.random.default_rng(211226)
    ix=[rng.integers(20,size=(100000,20)) for i in range(2)]
    same=np.random.default_rng(62801).integers(20,size=(100000,20))
    for key in vals[0]:
        x,y=(v[key] for v in vals)
        def fmt(d,b):
            return np.round([d.mean(),*np.quantile(b,[.025,.975])],6).tolist()
        print(key,fmt(x,x[same].mean(1)),fmt(y,y[same].mean(1)),
              fmt(x-y,x[ix[0]].mean(1)-y[ix[1]].mean(1)))
