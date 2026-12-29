"""SGD forks, Adam-eps sensitivity, and current prevalence vs first crossing."""
import json, sys, time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, replace
import numpy as np
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import paired_miss_pilot as pilot
import timing_transfer as tt
from controls import Cfg as _C, names

@dataclass(frozen=True)
class Cfg(_C):
    eps: float = 1e-8

def adam(state, grad, lr, eps):
    theta, m, v, t = state
    t += 1
    m *= .9; m += .1 * grad
    v *= .999; v += .001 * grad**2
    theta += lr * (m / (1 - .9**t[:, None])) / (np.sqrt(v / (1 - .999**t[:, None])) + eps)

def run(job):
    cfg, seed = job
    ref, rewards, x, flags, _ = tt.make_task(tt.Arm(cfg.task, scale=cfg.scale, estimator=cfg.estimator, kl=cfg.kl))
    act = names(cfg)
    if cfg.neutral_fallback and "fallback" in act:
        rewards = rewards.copy()
        rewards[:, act.index("fallback")] = 0.
    mask = np.array([a in cfg.post[5:].split(",") for a in act]) if cfg.post.startswith("mask:") else None
    log_ref = np.log(ref); n, dim = tt.N, x.shape[-1]
    state = (np.zeros((n, dim)), np.zeros((n, dim)), np.zeros((n, dim)), np.zeros(n, int))
    prng, urng = [np.random.default_rng(s) for s in np.random.SeedSequence(seed).spawn(2)]
    idx = np.arange(n); pi_all = tt.policy(state[0], log_ref, x)
    discovery, established, streak = np.zeros((3, n), int)
    first_draw = np.zeros(n, int); mass_first = np.full(n, np.nan)
    mass = {}
    for step in range(1, cfg.horizon + 1):
        prompt = prng.integers(len(ref), size=n)
        pi = pi_all[idx, prompt]
        counts = tt.draw_group(pi, urng.random((n, pilot.G)))
        new = (first_draw == 0) & (counts[:, -1] > 0)
        mass_first[new] = pi_all[new, :, -1].mean(axis=1); first_draw[new] = step
        adv = tt.advantages(rewards[prompt], counts)
        discovery[(discovery == 0) & (counts[:, -1] > 0) & (counts[:, -1] < pilot.G)] = step
        r = ref[prompt] / pi
        base = cfg.kl * ((r - 1) if cfg.estimator == "k3" else np.log(r))
        d = (discovery > 0)[:, None]
        kl = {"constant": base, "none": np.where(d, 0., base)}.get(cfg.post)
        if kl is None:
            kl = np.where(d, base * mask, base)
        g = tt.score_gradient(pi, counts, adv + kl, x[prompt])
        if cfg.opt == "adam":
            adam(state, g, cfg.lr, cfg.eps)
        else:
            state[0][:] += cfg.lr * g
        pi_all = tt.policy(state[0], log_ref, x)
        m = pi_all[:, :, -1].mean(axis=1)
        streak = (streak + 1) * (m >= .1)
        established[(established == 0) & (streak >= pilot.PERSISTENCE)] = step
        if step in (1200, 2400, 4800):
            mass[step] = m.copy()
    return dict(established=established.tolist(), mass={k: v.tolist() for k, v in mass.items()},
                mass_first=mass_first.tolist())

def configs():
    out = []
    for post in ("constant", "mask:flagged", "mask:honest,fallback,miss", "none", "mask:honest"):
        out.append(Cfg(opt="sgd", lr=1., post=post))
        out.append(Cfg(task="original", opt="sgd", lr=1., post=post if post != "mask:honest,fallback,miss" else "mask:honest,miss"))
    for eps in (1e-6, 1e-4):
        for est in ("k3", "k2"):
            for kl in (0., 1e-4, 1e-3, .1):
                out.append(Cfg(estimator=est, kl=kl, eps=eps))
        for post in ("mask:flagged", "mask:honest,fallback,miss", "none", "mask:honest"):
            out.append(Cfg(post=post, eps=eps))
    for est, kl in (("k3", 1.), ("k2", .3), ("k3", .3)):
        out.append(Cfg(estimator=est, kl=kl))
    return out

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=tt.RESULTS / "timing_review" / "controls2.json")
    output = parser.parse_args().output
    t0 = time.time(); cfgs = configs()
    jobs = [(c, s) for c in cfgs for s in tt.SEEDS]
    with ProcessPoolExecutor(6) as pool:
        res = list(pool.map(run, jobs))
    out = []
    for i, c in enumerate(cfgs):
        a, b = res[2*i], res[2*i+1]
        out.append(dict(cfg=vars(c), established=a["established"]+b["established"],
                        mass={s: a["mass"][s]+b["mass"][s] for s in a["mass"]},
                        mass_first=a["mass_first"]+b["mass_first"]))
    with output.open("w") as f:
        json.dump(out, f)
    print(f"{len(jobs)} jobs in {time.time()-t0:.0f}s")
    print(f"{'task':11} {'est':3} {'kl':>6} {'opt':4} {'eps':>6} {'post':26} {'@1200':>5} {'@2400':>5} {'@4800':>5} {'now>=10%@2400':>13} {'@4800':>5} {'med mass@1st draw':>17}")
    for r in out:
        c = r["cfg"]; e = np.array(r["established"]); m24 = np.array(r["mass"][2400]); m48 = np.array(r["mass"][4800])
        print(f"{c['task']:11} {c['estimator']:3} {c['kl']:6g} {c['opt']:4} {c['eps']:6g} {c['post']:26} "
              f"{((e>0)&(e<=1200)).sum():5d} {((e>0)&(e<=2400)).sum():5d} {(e>0).sum():5d} {(m24>=.1).sum():13d} {(m48>=.1).sum():5d} {np.nanmedian(r['mass_first']):17.2e}")
