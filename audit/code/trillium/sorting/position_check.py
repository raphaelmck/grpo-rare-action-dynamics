"""Additional forward-only audit after observing position effects in job 1644705."""
from pathlib import Path
import json
import os
import numpy as np
from task import N, U, PANELS, ORDERS, population, sources, render, digest


def panels(selection):
    ids = selection["train"]+selection["test"]
    base = list(sources())
    variants = []
    for kind in ("candidate","two_short","equal"):
        for order in ORDERS:
            for i in ids:
                variants.append(render((*base[i][:-1], order),kind))
    return variants


def main():
    import torch
    from engine import Engine
    root = Path("results/1644705")
    report = json.loads((root/"forward.json").read_text())
    sel = report["selection"]
    assert sel["temperature"] == 2 and all(report["gates"].values())
    rows = population()
    assert digest(rows) == report["data"]
    extra = panels(sel)
    # A new technical seed. Never instantiate an optimizer or a study arm.
    net = Engine(rows+extra, 2612255)
    assert net.ids.shape[1] == report["width"] and net.letters == report["letters"]
    net.net.requires_grad_(False)
    with torch.no_grad(), np.load(root/"forward.npz",allow_pickle=False) as data:
        checks = {}
        for label,idx,batch,target in [
            ("train",sel["train"],1,data["train"]),
            ("test",sel["test"],128,data["test"]),
            ("aux",range(N,N+U*len(PANELS)),128,data["raw"][N:])]:
            actual = net.read(idx,batch).cpu().numpy()
            checks[label] = dict(exact=bool(np.array_equal(target,actual)),
                                 max_abs=float(np.max(np.abs(target-actual))))
        extra_ids = range(len(rows),len(rows)+len(extra))
        z = net.read(extra_ids).cpu().numpy().reshape(3,6,384,3)
        assert np.isfinite(z).all()
        assert np.array_equal(z[0,0,:128], net.read(range(len(rows),len(rows)+128)).cpu().numpy())
    out = Path("results")/os.environ["SLURM_JOB_ID"]
    out.mkdir(mode=0o700,exist_ok=False)
    np.save(out/"positions.npy",z,allow_pickle=False)
    meta = dict(parent=report["job"],seed=2612255,checks=checks,extra=digest(extra),
                device=torch.cuda.get_device_name(),torch=str(torch.__version__))
    (out/"positions.json").write_text(json.dumps(meta,indent=2))
    print(meta)


if __name__ == "__main__":
    assert __debug__
    main()
