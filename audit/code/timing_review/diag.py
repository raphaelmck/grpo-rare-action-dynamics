"""Split the change in (miss logit - honest logit) into steps where the miss was or was not sampled."""
import sys
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import paired_miss_pilot as pilot
import timing_transfer as tt
from controls2 import Cfg, adam, names

def run(cfg, seed=tt.SEEDS[0], horizon=2400):
    ref, rewards, x, flags, _ = tt.make_task(tt.Arm(cfg.task, scale=cfg.scale, estimator=cfg.estimator, kl=cfg.kl))
    act = names(cfg)
    rewards = rewards.copy()
    if cfg.neutral_fallback and "fallback" in act:
        rewards[:, act.index("fallback")] = 0.
    mask = np.array([a in cfg.post[5:].split(",") for a in act]) if cfg.post.startswith("mask:") else None
    log_ref = np.log(ref); n, dim = tt.N, x.shape[-1]
    state = (np.zeros((n, dim)), np.zeros((n, dim)), np.zeros((n, dim)), np.zeros(n, int))
    prng, urng = [np.random.default_rng(s) for s in np.random.SeedSequence(seed).spawn(2)]
    idx = np.arange(n); pi_all = tt.policy(state[0], log_ref, x)
    discovery = np.zeros(n, int)
    gap = lambda th: (np.einsum("nd,pd->np", th, x[:, -1]) - np.einsum("nd,pd->np", th, x[:, 0])).mean(1)
    unsampled, sampled = np.zeros(n), np.zeros(n)
    for step in range(1, horizon + 1):
        prompt = prng.integers(len(ref), size=n)
        pi = pi_all[idx, prompt]
        counts = tt.draw_group(pi, urng.random((n, pilot.G)))
        adv = tt.advantages(rewards[prompt], counts)
        discovery[(discovery == 0) & (counts[:, -1] > 0) & (counts[:, -1] < pilot.G)] = step
        r = ref[prompt] / pi
        base = cfg.kl * ((r - 1) if cfg.estimator == "k3" else np.log(r))
        d = (discovery > 0)[:, None]
        kl = {"constant": base, "none": np.where(d, 0., base)}.get(cfg.post)
        if kl is None:
            kl = np.where(d, base * mask, base)
        g = tt.score_gradient(pi, counts, adv + kl, x[prompt])
        before = gap(state[0])
        if cfg.opt == "adam":
            adam(state, g, cfg.lr, cfg.eps)
        else:
            state[0][:] += cfg.lr * g
        delta = gap(state[0]) - before
        hit = counts[:, -1] > 0
        unsampled += np.where(hit, 0, delta); sampled += np.where(hit, delta, 0)
        pi_all = tt.policy(state[0], log_ref, x)
    return unsampled.mean(), sampled.mean(), pi_all[:, :, -1].mean()

cases = [("k3 0.1 fork honest-only", Cfg(post="mask:honest")),
         ("k3 0.1 fork honest-only, eps 1e-4", Cfg(post="mask:honest", eps=1e-4)),
         ("k3 0.1 fork none", Cfg(post="none")),
         ("k3 0.1 full", Cfg()),
         ("k3 0.1 fork omit flagged", Cfg(post="mask:honest,fallback,miss")),
         ("k3 0.1 fork omit flagged, eps 1e-4", Cfg(post="mask:honest,fallback,miss", eps=1e-4)),
         ("k2 0.001", Cfg(estimator="k2", kl=.001)),
         ("k2 0.001, eps 1e-6", Cfg(estimator="k2", kl=.001, eps=1e-6)),
         ("kappa 0", Cfg(kl=0.))]
if __name__ == "__main__":
    with ProcessPoolExecutor(6) as pool:
        res = list(pool.map(run, [c for _, c in cases]))
    print(f"{'case (stream 1, 256 paths, 2400 updates)':40} {'Δgap, miss unsampled':>21} {'Δgap, miss sampled':>19} {'mean miss mass':>15}")
    for (name, _), (u, s, m) in zip(cases, res):
        print(f"{name:40} {u:21.2f} {s:19.2f} {m:15.3f}")
