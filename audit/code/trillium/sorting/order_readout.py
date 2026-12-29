"""Additional descriptive readout candidate after calibration. No training code."""
import hashlib
import numpy as np
from task import ORDERS, probs, render, sources
from design import MARKS

AUDIT = "a1bba695e555a13778bec85a1b8d2431a74d5c3b66757e353361aaaa91a382fe"


def extra_rows(selection):
    source = list(sources())
    return [render((*source[i][:-1], order),"candidate")
            for order in ORDERS for i in selection["test"]]


def prefix_hash(engine, n):
    return hashlib.sha256(engine.ids[:n].cpu().numpy().astype("<i8").tobytes()).hexdigest()


def baseline(path):
    assert hashlib.sha256(path.read_bytes()).hexdigest() == AUDIT
    return np.load(path,allow_pickle=False)[0,:,256:,:]


def summarize(z, held, selection):
    # z and held are temperature-scaled logits. Original order depends on source.
    assert z.shape == (len(MARKS),6,128,3) and np.isfinite(z).all()
    original = np.array(selection["test"])%6
    np.testing.assert_array_equal(z[:,original,np.arange(128)],held[list(MARKS)])
    mask = np.arange(6)[:,None]!=original
    out = {}
    for step,logits in zip(MARKS,z):
        m = probs(logits,1)[:,:,2]
        prefix = f"order_{step}_"
        out[prefix+"other_five_M"] = float(m[mask].mean())
        out[prefix+"balanced_M"] = float(m.mean())
        out[prefix+"within_source_range"] = float(np.ptp(m,axis=0).mean())
        for j,letter in enumerate("ABC"):
            out[prefix+"balanced_M_at_"+letter] = float(m[np.array(ORDERS)[:,2]==j].mean())
    return out
