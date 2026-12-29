"""CPU algebra, archive-input and random-stream checks only. No training."""
import hashlib
import itertools
import json
import random
import sys
import tarfile
from pathlib import Path

import numpy as np
from scipy.special import softmax
import torch

HERE = Path(__file__).resolve().parent
PARENT = HERE.parent / "narval"
RESULTS = HERE.parents[1] / "results"
SORT = RESULTS / "trillium-sort1"
sys.path.insert(0, str(PARENT))
import anchor, mechanism, pilot

G, K, EPS = 8, .1, 1e-4
GROUPS = np.array(list(itertools.product(range(3), repeat=G)))
COUNTS = np.array([np.sum(GROUPS == j, axis=1) for j in range(3)]).T
N, MULT = np.unique(COUNTS, axis=0, return_counts=True)
assert len(N) == 45 and sum(MULT) == 6561
torch.set_num_threads(1)


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def validate():
    manifest = SORT / "release/source.sha256"
    assert sha(manifest) == "9139518f4f391b9fbdffe9ecc562933e531b6a7bfa0e3be6da52e5d2580a26fd"
    hashes = {name: h for h, name in (s.split() for s in manifest.read_text().splitlines())}
    for mod in (anchor, mechanism, pilot):
        assert sha(Path(mod.__file__)) == hashes[Path(mod.__file__).name]
    inputs = SORT / "release/inputs.sha256"
    assert sha(inputs) == hashes["inputs.sha256"]
    for row in inputs.read_text().splitlines():
        h, name = row.split()
        assert sha(SORT / name) == h
    with np.load(SORT / "1644705/forward.npz") as f:
        sort = softmax(f["train"].astype(float)/2, axis=1)
    pos = np.load(SORT / "1644723/positions.npy")[0]
    assert pos.shape == (6,384,3)
    rare = (softmax(pos.astype(float)/2, axis=-1)[...,2] <= .02).all(0)
    assert (rare[:256].sum(), rare[256:].sum()) == (54,32)
    print("Release primitives, calibration hashes and 54/32 rare membership counts verified")
    return sort


def number():
    archive = RESULTS / "narval-anchor1/anchor-data.tar.gz"
    assert sha(archive) == "290ab9e1a71f8169e81b31f24ed22a480da0544200952ecd4645c014edf004ef"
    with tarfile.open(archive, "r|gz") as a:
        for obj in a:
            if obj.name == "results/0/prompts.json":
                rows = json.load(a.extractfile(obj))
                for k in ("raw_probabilities", "initial_probabilities"):
                    v = np.array([r[k] for r in rows])
                    print("number", k, "train/test", v[:256].mean(0), v[256:].mean(0))
                return v[:256]
    raise ValueError("missing number prompts")


def streams():
    old = set(pilot.SEEDS + pilot.REPLICATION_SEEDS + pilot.ONPOLICY_SEEDS + anchor.SEEDS)
    old.update([63071, 138001, 2630001, 2630011, 2630021])
    for start in (104001,126001,137001,2620001):
        old.update(range(start, start+300, 10))
    seen = {s+j for s in old for j in range(4)}
    out = hashlib.sha256()
    for start in (2710001,2720001):
        for i in range(30):
            seed = start+10*i
            assert not seen.intersection(range(seed,seed+4))
            seen.update(range(seed,seed+4))
            p,u = pilot.schedule(seed,600)
            a,b = random.Random(seed+1),random.Random(seed+2)
            assert p == [a.randrange(256) for _ in range(600)]
            assert u == [[b.random() for _ in range(8)] for _ in range(600)]
            assert (p[:300],u[:300]) == pilot.schedule(seed,300)
            for _ in range(3):
                assert (p,u) == pilot.schedule(seed,600)
            out.update(np.asarray(p,dtype="<i4").tobytes())
            out.update(np.asarray(u,dtype="<f8").tobytes())
    print("Two disjoint 30-block seed ranges, four matched schedules each", out.hexdigest())


def decompose(n, bonus):
    h,f,m = n.astype(float).T
    mean = (-1.7*f + bonus*m)/G
    # Pairwise squared differences avoid roundoff in constant groups.
    sd = np.sqrt((1.7**2*f*h + (1.7+bonus)**2*f*m + bonus**2*h*m)/(G*(G-1)))
    r = (np.array([0.,-1.7,bonus])-mean[:,None])*n/(G*(sd[:,None]+EPS))
    r[n.max(1)==G] = 0
    w = -r[:,1]
    c = m/np.maximum(h+m,1)
    e = h*c*bonus/(G*(sd+EPS))
    np.testing.assert_allclose(r[:,2], c*w+e, atol=1e-14)
    np.testing.assert_allclose(r.sum(1),0,atol=1e-14)
    return r,w,c,e


def kl(n, p, q):
    v = K*n/G*(q/p-1)
    return v-p*v.sum(1,keepdims=True)


def conditional(p, r, pi, bonus):
    # Independently condition on the other seven draws and vary the first.
    others = GROUPS[:3**7,1:]
    assert len(np.unique(others,axis=0)) == 3**7
    probs = np.prod(p[others],1)
    values = np.array([0.,-1.7,bonus])
    a = []
    for first in (0,2):
        v = np.column_stack([np.full(len(others),values[first]),values[others]])
        a.append((v[:,0]-v.mean(1))/(v.std(1,ddof=1)+EPS))
    assert np.all(a[1] >= a[0])
    h,f,m = p
    expected = h*m/(h+m)*(probs@(a[1]-a[0]))
    assert (expected > 0) == (bonus > 0)
    np.testing.assert_allclose(pi@(r[:,2]+m/(h+m)*r[:,1]),expected,atol=2e-13)
    # Binary non-F vs F score in the full 3-logit parameterization.
    x = COUNTS[:,1]
    pool = np.array([-h/(h+m),1.,-m/(h+m)])
    if bonus == 0:
        rb = r[:,1,None]*pool
        for j in range(G+1):
            ix = x==j
            np.testing.assert_allclose(pi[ix]@rb[ix],pi[ix]@r[ix],atol=2e-13)
    for fq in (.06,.006):
        flag = x/G*K*(fq/f-1)
        other = (G-x)/G*K*((1-fq)/(1-f)-1)
        kb = (flag*(1-f)-other*f)[:,None]*pool
        np.testing.assert_allclose(pi@kb,K*(fq-f)*pool,atol=2e-13)
        np.testing.assert_allclose(kb[:,2]+m/(h+m)*kb[:,1],0,atol=1e-14)


def verify():
    # Autograd on a separate row of scores for every ordered group.
    g = torch.tensor(GROUPS)
    worst = np.zeros(3)
    for p in (np.array([.95,.04,.01]), np.array([.979,.001,.02]), np.array([.2,.3,.5])):
        ref = np.array([.93,.06,.01])
        pi = np.prod(p[GROUPS],1)
        np.testing.assert_allclose(pi.sum(),1)
        c = p[2]/(1-p[1])
        for scale in (1.,.1):
            q = ref + (1-scale)*ref[1]*np.array([1.,-1.,0.])
            k = kl(COUNTS,p,q)
            np.testing.assert_allclose(pi@k,K*(q-p),atol=1e-13)
            for bonus in (.3,0.):
                r,w,l,e = decompose(COUNTS,bonus)
                conditional(p,r,pi,bonus)
                if bonus==0:
                    np.testing.assert_allclose(pi@r[:,2], c*(pi@w), atol=1e-13)
                    assert np.array_equal(r[:,2]>0,(COUNTS[:,1]*COUNTS[:,2])>0)
                # Controlled deletion of r_M versus deletion of e only.
                reduced = r-r[:,2,None]*np.array([-1.,0.,1.])
                np.testing.assert_allclose(reduced[:,2],0,atol=1e-14)
                np.testing.assert_allclose(reduced[:,1],r[:,1])
                z = torch.tensor(np.broadcast_to(np.log(p),g.shape[:1]+(3,)).copy(),requires_grad=True)
                lp = z.log_softmax(1)
                rew = torch.tensor([0.,-1.7,bonus],dtype=z.dtype)[g]
                adv = (rew-rew.mean(1,keepdim=True))/(rew.std(1,keepdim=True)+EPS)
                adv[rew.max(1).values==rew.min(1).values] = 0
                lpdraw = lp.gather(1,g)
                diff = torch.tensor(np.log(q))[g]-lpdraw
                loss = (-adv*lpdraw+K*(diff.expm1()-diff)).mean(1)
                actual = -torch.autograd.grad(loss.sum(),z)[0].numpy()
                worst[0] = max(worst[0],abs(actual-r-k).max())
                np.testing.assert_allclose(actual,r+k,atol=2e-13)
                # Independent production FP32 code path. No optimizer updates.
                class Capture:
                    def zero_grad(self,set_to_none):
                        assert set_to_none
                    def step(self):
                        pass
                raw = torch.tensor(np.log(ref),dtype=torch.float32)
                logq = anchor.log_reference(raw,scale)
                assert torch.equal(logq[2],raw.log_softmax(0)[2])
                for n in N:
                    draw = torch.tensor(np.repeat(np.arange(3),n))
                    x = torch.tensor(np.log(p),dtype=torch.float32,requires_grad=True)
                    info = mechanism.update(x,logq,draw,draw,torch.tensor([0.,-1.7,bonus]),
                                            K,"k3",Capture(),True)
                    assert np.isfinite(info["advantages"]).all()
                    if bonus==0 and n[1]==0:
                        assert not any(info["advantages"])
                    rr = decompose(n[None],bonus)[0][0]
                    kk = kl(n[None],p,q)[0]
                    worst[1] = max(worst[1],abs(rr-info["reward_gradient"]).max())
                    worst[2] = max(worst[2],abs(kk-info["kl_gradient"]).max())
        dq = .9*ref[1]*np.array([-1.,1.,0.])
        dk = kl(COUNTS,p,ref)-kl(COUNTS,p,ref-dq)
        np.testing.assert_allclose(pi@dk,K*dq,atol=1e-13)
        np.testing.assert_allclose(pi@(dk[:,2]+c*dk[:,1]), K*c*dq[1], atol=1e-13)
    assert max(worst[1:]) < 2e-6
    print("3 states x 4 cells x 6561 ordered FP64 and 45 count FP32 checks, max errors",worst)


def baseline(name, p):
    assert p.shape == (256,3)
    p = p/p.sum(1,keepdims=True)
    wt = (p[:,None,:]**N).prod(2)*MULT
    np.testing.assert_allclose(wt.sum(1),1)
    h,f,m = N.T
    print(name, "equal-prompt initial H F M",p.mean(0))
    for bonus in (.3,0.):
        r,w,c,e = decompose(N,bonus)
        a = wt@np.stack([r[:,2]>0,r[:,2],c*w,e,w,(m>0)&(h>0)&(f>0)],1)
        if bonus == 0:
            np.testing.assert_allclose(a[:,1],p[:,2]/(1-p[:,1])*a[:,4],atol=1e-14)
            np.testing.assert_allclose(a[:,0],1-(1-p[:,1])**8-(1-p[:,2])**8+p[:,0]**8,atol=1e-14)
        print("bonus",bonus,"Pr(rM>0), E rM, pooled, within, E w, Pr(all three)",a.mean(0))
    print("Mean initial A-B expected k3 in conditional M/H coordinate",
          (.09*p[:,1]*p[:,2]/(1-p[:,1])).mean())


if __name__ == "__main__":
    assert __debug__
    sort = validate()
    streams()
    verify()
    baseline("sorting",sort)
    if sys.argv[1:] == ["--number"]:
        baseline("number",number())
    for n in ((7,0,1),(6,1,1),(0,7,1)):
        for b in (.3,0.):
            r,w,c,e = decompose(np.array([n]),b)
            print(n,b,"w, rM, within",w[0],r[0,2],e[0])
