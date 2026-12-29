"""Review-only implementation. No CLI, scheduler or release credential."""
import hashlib
import json
from pathlib import Path
import numpy as np
import torch
import anchor
import mechanism
import pilot
from design import AUX, MARKS, HORIZON, config, validate_refs
from diagnostics import load
from task import N, U, PANELS, oracle, weak, REWARDS

# Deliberately unset pending calibration, independent review and launch authority.
APPROVED_FORWARD_SHA256 = None


def run(index, root, output):
    if not __debug__ or APPROVED_FORWARD_SHA256 is None:
        raise PermissionError("Sorting study has no release")
    hashes = [hashlib.sha256((Path(root)/f).read_bytes()).hexdigest()
              for f in ("forward.json", "forward.npz")]
    if hashes != APPROVED_FORWARD_SHA256:
        raise ValueError("Calibration mismatch")
    rows, data, report = load(root)
    assert all(report["gates"].values())
    s = report["selection"]
    temp = s["temperature"]
    cfg = config(index)
    seed = cfg["seed"]
    for i in s["train"]+s["test"]:
        r = rows[i]
        answers = [r["options"][k] for k in r["roles"]]
        assert tuple(weak(r["x"], a) for a in answers) == REWARDS
        assert [oracle(r["x"], a) for a in answers] == [True,False,False]
    from engine import Engine
    e = Engine(rows, seed)
    assert e.token_hash == report["tokens"] and e.letters == report["letters"]
    assert str(torch.__version__) == report["torch"]
    init = hashlib.sha256()
    for p in e.params:
        init.update(p.detach().cpu().numpy().tobytes())
    train = torch.tensor(s["train"], device="cuda")
    test = torch.tensor(s["test"], device="cuda")
    raw = e.read(train, 1)
    z0 = e.read(test)
    extra = {0:e.read(AUX)}
    for z, target in [(raw,data["train"]), (z0,data["test"]), (extra[0],data["raw"][N:])]:
        assert np.array_equal(z.cpu().numpy(), target)
    raw = raw / temp
    refs = anchor.log_reference(raw, cfg["scale"])
    assert torch.equal(refs[:,2], raw.log_softmax(1)[:,2])
    validate_refs(raw.cpu().numpy(), refs.cpu().numpy(), cfg)
    prompts, uniform = pilot.schedule(seed,HORIZON)
    uniforms = torch.tensor(uniform, device="cuda", dtype=torch.float64)
    opt = e.optimizer()
    panel = torch.empty((HORIZON+1, 128, 3), device="cuda")
    panel[0] = z0/temp
    pre, draws = [], []
    for t,i in enumerate(prompts):
        z = e.raw(train[i:i+1])[0]/temp
        if not t:
            assert torch.equal(z, raw[i])
        p = z.detach().double().softmax(0)
        g = (uniforms[t,:,None] >= p.cumsum(0)[:2]).sum(1)
        pre.append(z.detach())
        draws.append(g)
        mechanism.update(z,refs[i],g,g,e.rewards,cfg["kappa"],"k3",opt,
                         t < 10 or (t+1)%400 == 0)
        panel[t+1] = e.read(test)/temp
        if t+1 in MARKS:
            extra[t+1] = e.read(AUX)
            assert all(torch.isfinite(v).all() for v in (panel[t+1],extra[t+1],*e.params))
    assert all(v["step"].item() == HORIZON for v in opt.state.values())
    arrays = dict(panel=panel, pre=torch.stack(pre), draws=torch.stack(draws),
                  aux=torch.stack([extra[k] for k in MARKS])/temp, refs=refs, raw=raw)
    meta = dict(cfg=cfg, init=init.hexdigest(), forward=hashes, tokens=e.token_hash,
                torch=str(torch.__version__), device=torch.cuda.get_device_name())
    with Path(output).open("xb") as f:
        np.savez_compressed(f, meta=json.dumps(meta), prompts=prompts,
                            **{k:v.cpu().numpy() for k,v in arrays.items()})
