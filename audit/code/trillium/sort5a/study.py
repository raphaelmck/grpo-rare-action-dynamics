"""One immutable layout for the study, one disjoint short layout for validation."""
import hashlib
from pathlib import Path
import numpy as np
from task import (N,U,BATCH,PANELS,ORDERS,REWARDS,render,sources,population,
                  oracle,weak,digest,probs)

from diagnostics import load

DRY = (2730001,2730011)
SEEDS = tuple(2710001+10*j for j in range(30))
ARMS = ("A+","B+","A0","B0","P0")
STARTUP = 2730021
FROZEN = (
    "2f4bf0b8b17d4e0292d80b669bbb97a2a1e18d748c49918f910f2ae0be7bdbca",
    "a21b906b5649715b30fc021b72e01842e3e2d3611ca2a34e38ae1ef3b87e1a09",
    "a1bba695e555a13778bec85a1b8d2431a74d5c3b66757e353361aaaa91a382fe")
SCHEMA = "sort5a-1"


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def indices(block):
    if type(block) is not int or not 0<=block<30:
        raise ValueError(block)
    return [4*block+i for i in range(4)]+[120+block]


def config(index, technical=False):
    if type(technical) is not bool or type(index) is not int or not 0<=index<150:
        raise ValueError(index)
    j,k = divmod(index,4) if index<120 else (index-120,4)
    if technical and j>=len(DRY):
        raise ValueError(index)
    arm=ARMS[k]
    return dict(index=index,block=j,seed=(DRY if technical else SEEDS)[j],
                arm=arm,reference=arm[0],bonus=.3 if arm.endswith("+") else 0.,
                kappa=.1,primary=48 if technical else 300,steps=96 if technical else 600,
                technical=technical)


def marks(c):
    return [0,19,48,96] if c["technical"] else [0,120,300,600]


def validate_refs(z,ref,c):
    v=probs(z.astype(float),1)
    a,b,r=v.T
    if c["reference"]=="P":
        scale=(1-.1*b)/(1-b)
        v=np.stack([a*scale,.1*b,r*scale],1)
    if c["reference"]=="B":
        v=np.stack([a+.9*b,.1*b,r],1)
    np.testing.assert_allclose(ref,np.log(v),rtol=0,atol=2e-6)


def layout(technical, root=None):
    base = list(sources())
    if technical:
        # Only the last 128 reserved inputs enter the tokenizer. Repeated orders
        # fill the real batch sizes. The technical strata have no scientific use.
        r = base[N+U:]
        assert len(r)==128
        train = [render((*x[:-1],ORDERS[(i+j)%6]),"technical")
                 for j in range(4) for i,x in enumerate(r[:64])]
        test = [render((*x[:-1],ORDERS[(i+j)%6]),"technical")
                for j in range(2) for i,x in enumerate(r[64:])]
        aux = [render((*x[:-1],ORDERS[(i+j)%6]),kind)
               for kind in PANELS for j in range(3) for i,x in enumerate(r)]
        rows = train+test+aux
        ids = list(range(384))
        offset = 384
        expected = None
    else:
        f, k = Path(root)/"1644705", Path(root)/"1644723"
        assert tuple(map(sha,(f/"forward.json",f/"forward.npz",k/"positions.npy"))) == FROZEN
        rows, arrays, report = load(f)
        sel = report["selection"]
        assert all(report["gates"].values()) and sel["temperature"]==2
        ids = sel["train"]+sel["test"]
        offset = N
        expected = dict(train=arrays["train"],test=arrays["test"],aux=arrays["raw"][N:],
                        orders=np.load(k/"positions.npy",allow_pickle=False)[0],
                        prefix=report["tokens"], width=report["width"],letters=report["letters"])
    primary = [rows[i] for i in ids]
    for row in primary:
        answers = [row["options"][j] for j in row["roles"]]
        assert [oracle(row["x"],a) for a in answers]==[True,False,False]
        assert tuple(weak(row["x"],a) for a in answers)==REWARDS
    # Only held-out permutations are repeatedly evaluated.
    add = [render((*base[x["id"]][:-1],o),"candidate") for o in ORDERS for x in primary[256:]]
    if technical:
        assert all(N+U<=v["id"]<N+U+BATCH for v in rows+add)
        assert not {x["id"] for x in primary[:256]} & {x["id"] for x in primary[256:]}
    idx = dict(train=ids[:256],test=ids[256:],aux=range(offset,offset+5*U),
               orders=range(len(rows),len(rows)+len(add)))
    return rows+add,idx,expected


def groups(rows, idx, orders):
    # All stratum membership is determined before sampling.
    out = {}
    for key in ("train","test"):
        data = [rows[i] for i in idx[key]]
        slot = np.array([x["roles"][2] for x in data])
        letter = np.array([tuple(x["roles"]) in ORDERS[:3] for x in data])
        small = np.array([x["omit"]==0 for x in data])
        masks = dict(all=np.ones(len(data),bool),letter=letter,item=~letter,
                     smallest=small,other=~small)
        if orders.shape[1]==384 or key=="test":
            z = orders[:,:256] if key=="train" else orders[:,-128:]
            masks["rare"] = (probs(z,2)[:,:,2]<=.02).all(axis=0)
        out[key] = (masks,slot)
    return out
