"""Shared training loop. This revision has no release for scientific execution."""
import gc
import hashlib
import json
import os
from pathlib import Path
import platform
import random
import socket
import time
from importlib.metadata import version
import numpy as np
import torch
import pilot, anchor, mechanism
from design import validate_refs
from study import SCHEMA, FROZEN, config, marks, layout, sha, digest

RELEASE = None


def authorize(c, control=False):
    if not __debug__ or c != config(c["index"],c["technical"]):
        raise PermissionError("configuration mismatch")
    if c["technical"] is not True:
        if RELEASE is None or control:
            raise PermissionError("scored execution disabled")
    elif control and c["index"] >= 3:
        raise PermissionError("unplanned repeat")


def fingerprint(tensors):
    h = hashlib.sha256()
    for t in tensors:
        h.update(t.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


def rng():
    h = hashlib.sha256(repr(random.getstate()).encode())
    state = np.random.get_state()
    h.update(state[1].tobytes())
    h.update(repr((state[0],state[2:])).encode())
    h.update(torch.get_rng_state().numpy().tobytes())
    if torch.cuda.is_available():
        h.update(torch.cuda.get_rng_state().cpu().numpy().tobytes())
    return h.hexdigest()


def environment():
    src = Path(__file__).parent
    fields = ("SLURM_JOB_ID","SLURM_JOB_NAME","SLURM_CLUSTER_NAME","SLURM_JOB_PARTITION",
              "SLURM_JOB_NODELIST","SLURM_ARRAY_JOB_ID","SLURM_ARRAY_TASK_ID","SLURM_JOB_GPUS",
              "SLURM_CPUS_ON_NODE","LOADEDMODULES","PYTORCH_ALLOC_CONF")
    env = dict(node=socket.gethostname(),python=platform.python_version(),torch=str(torch.__version__),
               packages={k:version(k) for k in ("peft","numpy","transformers","torch")},
               cuda=torch.version.cuda,cudnn=torch.backends.cudnn.version(),
               device=torch.cuda.get_device_name(),capability=torch.cuda.get_device_capability(),
               driver=os.environ["SORT_DRIVER"],source=sha(src/"source.sha256"),
               installed=os.environ["SORT_INSTALLED"],model=os.environ["SORT_MODEL_SHA"],
               scheduler={k:os.getenv(k) for k in fields})
    assert env["scheduler"]["SLURM_JOB_ID"] and "H100" in env["device"]
    return env


def initial(e, idx):
    return dict(train=e.read(idx["train"],1).cpu().numpy(),test=e.read(idx["test"]).cpu().numpy(),
                aux=e.read(idx["aux"]).cpu().numpy(),
                orders=e.read(idx["orders"]).reshape(6,128,3).cpu().numpy(),
                prefix=fingerprint([e.ids[:idx["orders"].start]]),width=e.ids.shape[1],letters=e.letters)


def clock(device):
    if device.type=="cuda":
        torch.cuda.synchronize()
    return time.perf_counter()


def trajectory(e, idx, expected, c, control=False):
    authorize(c,control)
    device=e.ids.device
    points = marks(c)
    end = c["primary"] if control else c["steps"]
    opt=e.optimizer()
    assert not opt.state
    init=fingerprint(e.params)
    actual=initial(e,idx)
    for k in actual:
        v=expected[k][:,-128:] if k=="orders" else expected[k]
        np.testing.assert_array_equal(actual[k],v)
    frozen=rng()
    train=torch.as_tensor(idx["train"],device=device)
    raw=torch.as_tensor(actual["train"],device=device)/2.
    refs=anchor.log_reference(raw,c["scale"])
    assert torch.equal(refs[:,2],raw.log_softmax(1)[:,2])
    validate_refs(raw.cpu().numpy(),refs.cpu().numpy(),c)
    prompts,uniforms=pilot.schedule(c["seed"],end)
    u=torch.tensor(uniforms,dtype=torch.float64,device=device)
    panel=torch.empty((end+1,128,3),device=device)
    panel[0]=torch.as_tensor(actual["test"],device=device)/2.
    aux=[torch.as_tensor(actual["aux"],device=device)/2.]
    orders=[torch.as_tensor(actual["orders"],device=device)/2.]
    traces={k:[] for k in ("pre","draws","advantages","reward_gradient","kl_gradient")}
    times, snapshots = [], {}
    for step,i in enumerate(prompts,1):
        a=clock(device)
        z=e.raw(train[i:i+1])[0]/2.
        if step==1:
            assert torch.equal(z,raw[i])
        p=z.detach().double().softmax(0)
        g=(u[step-1,:,None]>=p.cumsum(0)[:2]).sum(1)
        info=mechanism.update(z,refs[i],g,g,e.rewards,c["kappa"],"k3",opt,
                              c["technical"] or step<=10 or step%400==0)
        traces["pre"].append(z.detach())
        traces["draws"].append(g)
        for k in ("advantages","reward_gradient","kl_gradient"):
            traces[k].append(info[k])
        panel[step]=e.read(idx["test"])/2.
        b=clock(device)
        if step in points and not control:
            aux.append(e.read(idx["aux"])/2.)
            orders.append(e.read(idx["orders"]).reshape(6,128,3)/2.)
        d=clock(device)
        times.append((b-a,d-b))
        if step in points:
            assert rng()==frozen
        if step in {c["primary"],end}:
            assert len(opt.state)==len(e.params)
            assert all(st["step"].item()==step for st in opt.state.values())
            tensors=list(e.params)+[opt.state[p][k] for p in e.params for k in
                                    ("exp_avg","exp_avg_sq","step")]
            assert all(torch.isfinite(v).all() for v in tensors)
            snapshots[str(step)]=fingerprint(tensors)
    out={k:torch.stack(v).cpu().numpy() if k in ("pre","draws") else np.asarray(v,np.float32)
         for k,v in traces.items()}
    out.update(panel=panel.cpu().numpy(),raw=raw.cpu().numpy(),refs=refs.cpu().numpy(),
               prompts=np.asarray(prompts),aux=torch.stack(aux).cpu().numpy(),
               orders=torch.stack(orders).cpu().numpy(),times=np.asarray(times))
    assert all(np.isfinite(v).all() for v in out.values()) and frozen==rng()
    return out,dict(init=init,snapshots=snapshots,rng=frozen,tokens=actual["prefix"])


def execute(c, dest, env, root=None, control=False):
    authorize(c,control)
    start=time.perf_counter()
    from engine import Engine
    torch.cuda.reset_peak_memory_stats()
    rows,idx,expected=layout(c["technical"],root)
    if c["technical"]:
        expected=read_baseline(dest)
    random.seed(c["seed"])
    np.random.seed(c["seed"])
    e=Engine(rows,c["seed"])
    arrays,meta=trajectory(e,idx,expected,c,control)
    meta.update(schema=SCHEMA,config=c,control=control,data=digest(rows),environment=env,
                inputs=list(FROZEN) if not c["technical"] else sha(dest/"baseline.npz"))
    name=("repeat-" if control else "")+str(c["index"])
    out=dest/(name+".npz")
    before=clock(e.ids.device)
    with out.open("xb") as f:
        np.savez_compressed(f,meta=json.dumps(meta,sort_keys=True),**arrays)
        f.flush()
        os.fsync(f.fileno())
    done=clock(e.ids.device)
    receipt=dict(file=out.name,sha256=sha(out),size=out.stat().st_size,
                 seconds=done-start,write_seconds=done-before,
                 peak_bytes=torch.cuda.max_memory_allocated(),metadata=meta,
                 core_seconds=float(arrays["times"][:,0].sum()),
                 diagnostic_seconds=float(arrays["times"][:,1].sum()))
    with (dest/(name+".json")).open("x") as f:
        json.dump(receipt,f,allow_nan=False)
    del e
    gc.collect()
    torch.cuda.empty_cache()
    print(name,round(receipt["seconds"],2),"s including writes",flush=True)


def read_baseline(dest):
    with np.load(dest/"baseline.npz",allow_pickle=False) as archive:
        return {k:archive[k].tolist() if k in ("width","letters","prefix") else archive[k]
                for k in archive.files}


def dry():
    if not __debug__ or RELEASE is not None:
        raise PermissionError("validation only")
    from engine import Engine
    env=environment()
    dest=Path("results")/os.environ["SLURM_JOB_ID"]
    dest.mkdir(mode=0o700,exist_ok=False)
    rows,idx,_=layout(True)
    e=Engine(rows,2630021)
    with (dest/"baseline.npz").open("xb") as f:
        np.savez_compressed(f,**initial(e,idx))
    del e
    gc.collect()
    torch.cuda.empty_cache()
    for i in range(6):
        execute(config(i,True),dest,env)
        if i<3:
            execute(config(i,True),dest,env,control=True)


if __name__=="__main__":
    import sys
    if sys.argv[1:]!=["technical-only"]:
        raise SystemExit("technical-only")
    dry()
