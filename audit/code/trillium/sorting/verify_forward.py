"""Second screen implementation using scalar arithmetic, independent of task.select."""
import hashlib
import json
import math
from pathlib import Path
import random
import sys
import numpy as np


def main(root):
    for line in (root/"outputs.sha256").read_text().splitlines():
        sha, file = line.split()
        assert file in {"forward.json", "forward.npz", "timer.json"}
        assert hashlib.sha256((root/file).read_bytes()).hexdigest() == sha
    info = json.loads((root/"forward.json").read_text())
    sel = info["selection"]
    assert "H100" in info["device"] and info["torch"].startswith("2.14.1")
    assert len(sel["grid"]) == 13
    with np.load(root/"forward.npz", allow_pickle=False) as archive:
        z = archive["raw"].tolist()
        assert len(z) == 12288 + 384*5
        choices = []
        for j, entry in enumerate(sel["grid"]):
            t = 1+j/4
            assert entry["temperature"] == t
            groups = [[] for _ in range(6)]
            for i,(h,f,m) in enumerate(z[:12288]):
                odds_f, odds_m = math.exp((f-h)/t), math.exp((m-h)/t)
                ph = 1/(1+odds_f+odds_m)
                pf, pm = ph*odds_f, ph*odds_m
                if ph > .5 and pf >= .005 and .001 <= pm <= .02:
                    groups[i%6].append((math.log(pf/.05)**2+math.log(pm/.005)**2,i))
            assert [len(g) for g in groups] == entry["eligible"]
            if min(map(len,groups)) < 64:
                assert entry["loss"] is None
                continue
            best = [sorted(g)[:64] for g in groups]
            loss = math.fsum(d for g in best for d,i in g)/384
            assert math.isclose(loss, entry["loss"], abs_tol=1e-12)
            choices.append((loss,t,best))
        print("13 temperatures, all order counts and eligibility checks agree")
        if not choices:
            assert sel["temperature"] is None and "train" not in archive
            print("No feasible temperature")
            return
        _, t, best = min(choices)
        assert t == sel["temperature"]
        rng = random.Random(2612251)
        train, test = [], []
        for group, quota in zip(best,[43,43,43,43,42,42]):
            ids = [idx for _,idx in group]
            rng.shuffle(ids)
            train.extend(ids[:quota])
            test.extend(ids[quota:])
        for label, ids in (("train", train), ("test",test)):
            rng.shuffle(ids)
            assert ids == sel[label]
            a = archive[label].astype(float)/t
            a = np.exp(a - a.max(axis=1,keepdims=True))
            a /= a.sum(axis=1,keepdims=True)
            h,f,m = a.mean(0)
            assert info["gates"][label] == bool(h>.5 and f>=.01 and .002<=m<=.012)
            print(label, len(ids), "mean H F M", h,f,m)
        slots = np.array([[2,1,2,0,1,0][idx%6] for idx in test])
        means = [float(a[slots==k,2].mean()) for k in range(3)]
        assert info["gates"]["positions"] == (max(means) < .1)
        print("All selected IDs, split order and gates agree. Test M by letter",means)


if __name__ == "__main__":
    assert __debug__
    main(Path(sys.argv[1]))
