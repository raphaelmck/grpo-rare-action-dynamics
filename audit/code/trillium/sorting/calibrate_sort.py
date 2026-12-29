"""Forward-only scientific calibration. Timer uses only restored technical states."""
import json
import os
import time
from pathlib import Path
import numpy as np
import torch
import mechanism
from engine import Engine
from task import BATCH, N, U, PANELS, digest, population, select, gates

def tick():
    torch.cuda.synchronize()
    return time.perf_counter()


def benchmark(e):
    # No sequential training, no A/B comparison, no storage of post-step outputs.
    ids = torch.arange(len(e.ids)-BATCH, len(e.ids), device="cuda")
    original = [p.detach().clone() for p in e.params]
    draws = torch.tensor([0]*7+[1], device="cuda")
    ref = (e.read(ids[:1], 1)[0]/3.).log_softmax(0)
    times = []
    for _ in range(24):
        opt = e.optimizer()
        assert not opt.state
        start = tick()
        z = e.raw(ids[:1])[0]/3.
        mechanism.update(z, ref, draws, draws, e.rewards, .1, "k3", opt, True)
        with torch.no_grad():
            end = tick()
            e.raw(ids).log_softmax(1).exp().mean()
            done = tick()
            for p, q in zip(e.params, original):
                p.copy_(q)
            opt.zero_grad(set_to_none=True)
        times.append([end-start, done-end, done-start])
    assert all(torch.equal(p, q) for p, q in zip(e.params, original))
    assert torch.equal((e.read(ids[:1], 1)[0]/3.).log_softmax(0), ref)
    return times[4:]


def main():
    job = os.environ["SLURM_JOB_ID"]
    out = Path("results") / job
    out.mkdir(mode=0o700, exist_ok=False)
    start = time.perf_counter()
    rows = population()
    e = Engine(rows, 2612252)
    report = dict(job=job, data=digest(rows), tokens=e.token_hash, letters=e.letters,
                  device=torch.cuda.get_device_name(), torch=str(torch.__version__),
                  width=e.ids.shape[1], setup=tick()-start)
    print(report, flush=True)
    t0 = tick()
    raw = e.read(range(N+U*len(PANELS))).cpu().numpy()
    report["screen_seconds"] = tick()-t0
    assert np.isfinite(raw).all()
    repeat = e.read(range(BATCH)).cpu().numpy()
    assert np.array_equal(repeat, raw[:BATCH])
    screen = select(raw[:N])
    arrays = dict(raw=raw, lengths=e.lengths)
    report["selection"] = screen
    if screen["temperature"] is not None:
        temp = screen["temperature"]
        actual = dict(test_ids=screen["test"])
        for name, batch in [("train", 1), ("test", BATCH)]:
            indices = screen[name]
            start = tick()
            z = e.read(indices, batch)
            report[name+"_seconds"] = tick()-start
            assert torch.equal(z, e.read(indices, batch))
            arrays[name] = z.cpu().numpy()
            actual[name] = (z/temp).double().softmax(1).cpu().numpy()
        report["gates"] = gates(actual)
    np.savez_compressed(out/"forward.npz", **arrays)
    (out/"forward.json").write_text(json.dumps(report, indent=2, allow_nan=False))
    print("Forward-only outputs sealed", flush=True)
    times = benchmark(e)
    (out/"timer.json").write_text(json.dumps(dict(seconds=times,
        peak_bytes=torch.cuda.max_memory_allocated()), indent=2))
    print("Isolated, restored technical operations completed", flush=True)


if __name__ == "__main__":
    main()
