"""Describe the additional forward-only check. No role in panel selection."""
import json
from pathlib import Path
import sys
import numpy as np
from task import digest, ORDERS, probs
from position_check import panels


def summarize(root, extra):
    info = json.loads((root/"forward.json").read_text())
    sel = info["selection"]
    meta = json.loads((extra/"positions.json").read_text())
    assert meta["parent"] == info["job"] and meta["extra"] == digest(panels(sel))
    logits = np.load(extra/"positions.npy",allow_pickle=False)
    assert logits.shape == (3,6,384,3) and np.isfinite(logits).all()
    ids = np.array(sel["train"]+sel["test"])
    original = ids%6
    with np.load(root/"forward.npz",allow_pickle=False) as data:
        assert np.array_equal(data["raw"][ids],logits[0,original,np.arange(384)])
    result = dict(repeat=meta["checks"])
    for kind,z in zip(("main","two_short","equal"),logits):
        result[kind] = {}
        for label,idx in [("train",np.arange(256)),("test",np.arange(256,384))]:
            p = probs(z[:,idx], sel["temperature"])
            obs = original[idx]
            fixed = p[obs,np.arange(len(idx))]
            alt = p[np.arange(6)[:,None]!=obs]
            m = p[:,:,2]
            result[kind][label] = dict(
                displayed=fixed.mean(0).tolist(),
                other_five=alt.mean(0).tolist(),
                balanced=p.mean((0,1)).tolist(),
                mean_M_range=float(np.ptp(m,axis=0).mean()),
                any_M_ge_10pct=int((m.max(0)>=.1).sum()),
                all_M_le_2pct=int((m.max(0)<=.02).sum()),
                mean_M_per_slot=[float(m[np.array(ORDERS)[:,2]==j].mean()) for j in range(3)])
    return result


if __name__ == "__main__":
    assert __debug__
    print(json.dumps(summarize(*map(Path,sys.argv[1:])),allow_nan=False,indent=2))
