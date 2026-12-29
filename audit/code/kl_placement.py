"""Which part of the post-discovery KL drives establishment? Apply the sampled k3 term
only on chosen actions (per-action coefficient vector), Adam as in the pilot."""
import sys, numpy as np
sys.path.insert(0, '.')
import paired_miss_pilot as M

def grad_vec(pi, counts, x, klv):
    centered = M.REWARD - (counts @ M.REWARD / M.G)[:, None]
    std = np.sqrt((counts * centered**2).sum(axis=1) / (M.G - 1))
    adv = centered / (std[:, None] + 1e-4)
    w = (counts / M.G) * (adv - klv * (1 - M.REFERENCE / pi))
    return (w - pi * w.sum(axis=1, keepdims=True)) @ x

x = M.features(0.)
pre_seed, post_seed = np.random.SeedSequence(M.SEED).spawn(2)
pre = np.random.default_rng(pre_seed).random((M.HORIZON, M.PATHS, M.G))
postd = np.random.default_rng(post_seed).random((2399, M.PATHS, M.G))
first, _, batch, fork, p, _ = M.discover(x, .1, pre)
ids = np.flatnonzero(first)
arms = {"none (0,0,0)": [0, 0, 0], "full 0.1": [.1, .1, .1], "honest+flagged only": [.1, .1, 0],
        "miss only": [0, 0, .1], "honest only": [.1, 0, 0], "flagged only": [0, .1, 0]}
for name, klv in arms.items():
    klv = np.array(klv)
    state = tuple(part[ids].copy() for part in fork); n = len(ids)
    streak = np.zeros(n, int); conf = np.zeros(n, int); pi = M.policy(state[0], x)
    for step in range(1, 2401):
        counts = batch[ids] if step == 1 else M.sample_counts(pi, postd[step - 2, ids])
        M.update(state, grad_vec(pi, counts, x, klv))
        pi = M.policy(state[0], x)
        streak = (streak + 1) * (pi[:, 2] >= .1); conf[(conf == 0) & (streak >= 20)] = step
    print(f"{name:22s} established by 2400: {(conf>0).sum()}/{n}   median pi at 2400 (h,f,m) = {np.median(pi,0).round(4)}")
