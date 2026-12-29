"""Validate optional readout with measured baseline repeated as a static fixture."""
import json
from pathlib import Path
import sys
import numpy as np
from order_readout import baseline, extra_rows, summarize
from position_check import panels
from design import MARKS


def main(root):
    parent = root/"1644705"
    check = root/"1644723"
    s = json.loads((parent/"forward.json").read_text())["selection"]
    full = panels(s)
    assert extra_rows(s) == [r for i,r in enumerate(full[:6*384]) if i%384>=256]
    audit = baseline(check/"positions.npy")/np.float32(s["temperature"])
    z = np.stack([audit]*len(MARKS))
    with np.load(parent/"forward.npz",allow_pickle=False) as data:
        held = np.broadcast_to(data["test"]/np.float32(s["temperature"]),(2401,128,3))
    values = summarize(z,held,s)
    ref = json.loads((check/"summary.json").read_text())["main"]["test"]
    for t in MARKS:
        assert abs(values[f"order_{t}_other_five_M"]-ref["other_five"][2]) < 1e-12
        assert abs(values[f"order_{t}_balanced_M"]-ref["balanced"][2]) < 1e-12
    z[0,s["test"][0]%6,0,2] += 1.
    try:
        summarize(z,held,s)
    except AssertionError:
        pass
    else:
        raise AssertionError("permuted readout corruption accepted")
    print("768 matched prompts, original order, other-five and balanced means verified")
    print("Corrupted original-order readout rejected")


if __name__ == "__main__":
    assert __debug__
    main(Path(sys.argv[1]))
