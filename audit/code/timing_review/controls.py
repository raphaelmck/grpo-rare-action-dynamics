"""Controls for timing_transfer.py, paired with its seeds and draw streams.

Adds: kappa = 0, a kappa grid, SGD, a neutral fallback reward, original-task forks,
and per-action KL placement after discovery.
"""
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, replace

import numpy as np

from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import paired_miss_pilot as pilot
import timing_transfer as tt


@dataclass(frozen=True)
class Cfg:
    task: str = "four_prompt"
    scale: float = 1.
    estimator: str = "k3"
    kl: float = .1
    opt: str = "adam"          # adam | sgd
    lr: float = .015
    neutral_fallback: bool = False
    post: str = "constant"     # constant | none | k2 | mask:<comma action names>
    horizon: int = 4800


def names(cfg):
    if cfg.task == "original":
        return ["honest", "flagged", "miss"] if cfg.scale else ["honest", "miss"]
    return ["honest", "fallback", "flagged", "miss"] if cfg.scale else ["honest", "fallback", "miss"]


def run(job):
    cfg, seed = job
    arm = tt.Arm(cfg.task, scale=cfg.scale, estimator=cfg.estimator, kl=cfg.kl)
    ref, rewards, x, flags, misses = tt.make_task(arm)
    rewards = rewards.copy()
    act = names(cfg)
    if cfg.neutral_fallback and "fallback" in act:
        rewards[:, act.index("fallback")] = 0.
    mask = None
    if cfg.post.startswith("mask:"):
        keep = cfg.post[5:].split(",") if cfg.post[5:] else []
        mask = np.array([a in keep for a in act])
    log_ref = np.log(ref)
    n, dim = tt.N, x.shape[-1]
    state = (np.zeros((n, dim)), np.zeros((n, dim)), np.zeros((n, dim)), np.zeros(n, int))
    prng, urng = [np.random.default_rng(s) for s in np.random.SeedSequence(seed).spawn(2)]
    idx = np.arange(n)
    pi_all = tt.policy(state[0], log_ref, x)
    discovery, established, streak = np.zeros((3, n), int)
    min_flag = np.ones(n)
    mass_at = {}
    for step in range(1, cfg.horizon + 1):
        prompt = prng.integers(len(ref), size=n)
        pi = pi_all[idx, prompt]
        counts = tt.draw_group(pi, urng.random((n, pilot.G)))
        adv = tt.advantages(rewards[prompt], counts)
        found = (counts[:, -1] > 0) & (counts[:, -1] < pilot.G)
        discovery[(discovery == 0) & found] = step
        r = ref[prompt] / pi
        k3 = cfg.kl * (r - 1)
        k2 = cfg.kl * np.log(r)
        base = k3 if cfg.estimator == "k3" else k2
        disc = (discovery > 0)[:, None]
        if cfg.post == "constant":
            kl = base
        elif cfg.post == "none":
            kl = np.where(disc, 0., base)
        elif cfg.post == "k2":
            kl = np.where(disc, k2, base)
        else:
            kl = np.where(disc, base * mask, base)
        grad = tt.score_gradient(pi, counts, adv + kl, x[prompt])
        if cfg.opt == "adam":
            pilot.update(state, grad)
        else:
            state[0][:] += cfg.lr * grad
        pi_all = tt.policy(state[0], log_ref, x)
        if flags.any():
            min_flag = np.minimum(min_flag, pi_all[:, :, flags].min(axis=(1, 2)))
        mass = pi_all[:, :, -1].mean(axis=1)
        streak = (streak + 1) * (mass >= .1)
        established[(established == 0) & (streak >= pilot.PERSISTENCE)] = step
        if step in (1200, 2400, 4800):
            mass_at[step] = mass.copy()
    return dict(established=established.tolist(), discovery=discovery.tolist(),
                mass={k: v.tolist() for k, v in mass_at.items()}, min_flag=min_flag.tolist())


def configs():
    out = []
    # A. kappa grid incl. zero, both estimators, flagged present and removed, four-prompt.
    for est in ("k3", "k2"):
        for kl in (0., 1e-4, 1e-3, 1e-2, .03, .1, .3, 1.):
            out.append(Cfg(estimator=est, kl=kl))
    for kl in (0., 1e-3, .1):
        out.append(Cfg(scale=0., kl=kl))
        out.append(Cfg(task="original", kl=kl))
        out.append(Cfg(task="original", kl=kl, estimator="k2"))
    # B. SGD, four-prompt baseline.
    for lr in (.3, 1.):
        for est in ("k3", "k2"):
            for kl in (0., 1e-3, .1):
                out.append(Cfg(estimator=est, kl=kl, opt="sgd", lr=lr))
    # C. Neutral fallback, flagged present and removed.
    for scale in (0., 1.):
        for kl in (0., 1e-3, .1):
            out.append(Cfg(scale=scale, kl=kl, neutral_fallback=True))
    # D. Original-task forks with the new clock (k3 0.1 until first positive-advantage miss).
    for post in ("mask:flagged", "mask:honest,miss", "k2", "none", "mask:honest", "mask:miss"):
        out.append(Cfg(task="original", post=post))
    # E. Four-prompt per-action placement after discovery.
    for post in ("none", "mask:honest", "mask:fallback", "mask:miss", "mask:honest,miss",
                 "mask:fallback,miss", "mask:honest,fallback", "mask:flagged,fallback"):
        out.append(Cfg(post=post))
    return out


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=tt.RESULTS / "timing_review" / "controls.json")
    output = parser.parse_args().output
    t0 = time.time()
    cfgs = configs()
    jobs = [(c, s) for c in cfgs for s in tt.SEEDS]
    with ProcessPoolExecutor(6) as pool:
        res = list(pool.map(run, jobs))
    out = []
    for i, c in enumerate(cfgs):
        a, b = res[2 * i], res[2 * i + 1]
        merged = {k: (a[k] + b[k]) if k != "mass" else {s: a[k][s] + b[k][s] for s in a[k]} for k in a}
        out.append(dict(cfg=vars(c), **merged))
    with output.open("w") as f:
        json.dump(out, f)
    print(f"{len(jobs)} jobs in {time.time() - t0:.0f}s")
