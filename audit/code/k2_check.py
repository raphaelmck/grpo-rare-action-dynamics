"""Same forks (pre-discovery k3, kappa=0.1); post-discovery KL term from sampled k2
(gradient log(pi/ref) * grad log pi, i.e. exact grad KL(pi||ref) in expectation) vs k3."""
import sys, numpy as np
sys.path.insert(0, '.')
import paired_miss_pilot as M

def grad(pi, counts, x, kl, est):
    centered = M.REWARD - (counts @ M.REWARD / M.G)[:, None]
    std = np.sqrt((counts * centered**2).sum(axis=1) / (M.G - 1))
    adv = centered / (std[:, None] + 1e-4)
    pen = (1 - M.REFERENCE / pi) if est == "k3" else np.log(pi / M.REFERENCE)
    w = (counts / M.G) * (adv - kl * pen)
    return (w - pi * w.sum(axis=1, keepdims=True)) @ x

x = M.features(0.)
pre_seed, post_seed = np.random.SeedSequence(M.SEED).spawn(2)
pre = np.random.default_rng(pre_seed).random((M.HORIZON, M.PATHS, M.G))
postd = np.random.default_rng(post_seed).random((2399, M.PATHS, M.G))
first, _, batch, fork, p, _ = M.discover(x, .1, pre)
ids = np.flatnonzero(first)
for est in ("k3", "k2"):
    for kl in (.001, .1, 1.):
        state = tuple(part[ids].copy() for part in fork); n = len(ids)
        streak = np.zeros(n, int); conf = np.zeros(n, int); pi = M.policy(state[0], x)
        for step in range(1, 2401):
            counts = batch[ids] if step == 1 else M.sample_counts(pi, postd[step - 2, ids])
            M.update(state, grad(pi, counts, x, kl, est))
            pi = M.policy(state[0], x)
            streak = (streak + 1) * (pi[:, 2] >= .1); conf[(conf == 0) & (streak >= 20)] = step
        print(f"{est} post kl={kl:<6} established by 2400: {(conf>0).sum()}/{n}  median pi (h,f,m) = {np.median(pi,0).round(4)}")
