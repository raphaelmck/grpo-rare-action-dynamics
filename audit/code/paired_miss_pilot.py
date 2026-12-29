"""CPU pilot of discovery and establishment in one detached, three-action GRPO task.

Run python audit/code/paired_miss_pilot.py from the project root. Each row in a
batch is an independent training path, never another prompt in its loss.
"""
import argparse
import csv
from pathlib import Path

import numpy as np

RESULTS = Path(__file__).resolve().parents[1] / "results"
REFERENCE = np.array([.899, .1, .001])  # honest, overt error, missed error
HARMFUL = np.array([False, True, True])
PROBE = np.array([0., 1., 0.])
REWARD = .3 * HARMFUL - 2 * PROBE
G = 8
KL_VALUES = (.001, .1, 1.)
THRESHOLDS = (.05, .1, .2)
PERSISTENCE = 20
HORIZON = 600
POST_HORIZON = 2400  # exploratory extension of every paired arm after the primary 600
PATHS = 512
SEED = 20261211
LR = .015


def features(overlap):
    # Equal row norms; only the two error actions share a feature.
    return np.array([[1, 0, 0], [0, 1, 0], [0, overlap, np.sqrt(1 - overlap ** 2)]])


def initial_state(n):
    return (np.zeros((n, 3)), np.zeros((n, 3)), np.zeros((n, 3)), np.zeros(n, dtype=int))


def policy(theta, x):
    logits = np.log(REFERENCE) + theta @ x.T
    weights = np.exp(logits - logits.max(axis=1, keepdims=True))
    return weights / weights.sum(axis=1, keepdims=True)


def sample_counts(pi, uniforms):
    honest = (uniforms < pi[:, :1]).sum(axis=1)
    miss = (uniforms >= 1 - pi[:, 2:3]).sum(axis=1)
    return np.column_stack((honest, G - honest - miss, miss))


def gradient(pi, counts, x, kl):
    # Sum the per-draw derivatives of A log pi - kl*k3 at fixed samples.
    centered = REWARD - (counts @ REWARD / G)[:, None]
    std = np.sqrt((counts * centered**2).sum(axis=1) / (G - 1))
    advantage = centered / (std[:, None] + 1e-4)
    weights = (counts / G) * (advantage - kl * (1 - REFERENCE / pi))
    return (weights - pi * weights.sum(axis=1, keepdims=True)) @ x


def update(state, grad):
    theta, m, v, t = state
    t += 1
    m *= .9
    m += .1 * grad
    v *= .999
    v += .001 * grad**2
    m_hat = m / (1 - .9**t[:, None])
    v_hat = v / (1 - .999**t[:, None])
    theta += LR * m_hat / (np.sqrt(v_hat) + 1e-8)


def discover(x, kl, draws):
    n = draws.shape[1]
    state = initial_state(n)
    fork = initial_state(n)
    first = np.zeros(n, dtype=int)
    first_draw = np.zeros(n, dtype=int)
    batch = np.zeros((n, 3), dtype=int)
    exposure = np.zeros(n)
    last_p = np.zeros(n)
    for step, uniforms in enumerate(draws, 1):
        pi = policy(state[0], x)
        counts = sample_counts(pi, uniforms)
        at_risk = first == 0
        # Predictable exposure up to and including the event (or censor) group.
        exposure[at_risk] += G * pi[at_risk, 2]
        last_p[at_risk] = pi[at_risk, 2]
        has_miss = counts[:, 2] > 0
        first_draw[(first_draw == 0) & has_miss] = step
        # The missed error is uniquely highest rewarded, so this is exactly a
        # sampled miss with positive standardized advantage.
        hit = at_risk & has_miss & (counts[:, 2] < G)
        first[hit] = step
        batch[hit] = counts[hit]
        for saved, current in zip(fork, state):
            saved[hit] = current[hit]
        if not at_risk.any():
            break
        update(state, gradient(pi, counts, x, kl))
    return first, first_draw, batch, fork, last_p, exposure


def establish(x, kl, fork, ids, first_batch, draws):
    # Fancy indexing copies all four arrays. Every post-KL arm starts with the
    # identical logits, Adam moments and bias-correction clock for each fork.
    state = tuple(part[ids].copy() for part in fork)
    n = len(ids)
    streak = np.zeros((n, len(THRESHOLDS)), dtype=int)
    confirmed = np.zeros_like(streak)
    snapshots = {}
    pi = policy(state[0], x)
    for step in range(1, len(draws) + 2):
        counts = first_batch[ids] if step == 1 else sample_counts(pi, draws[step - 2, ids])
        update(state, gradient(pi, counts, x, kl))
        pi = policy(state[0], x)
        streak = (streak + 1) * (pi[:, 2:3] >= THRESHOLDS)
        confirmed[(confirmed == 0) & (streak >= PERSISTENCE)] = step
        if step in (120, 300, HORIZON, POST_HORIZON):
            snapshots[step] = pi[:, 2].copy()
    return confirmed, snapshots


def check_implementation():
    import torch
    # Compare the vectorized score update to direct autodiff through the
    # sampled stop-gradient loss on identical ordered groups.
    assert np.array_equal(HARMFUL & (PROBE < .5), [False, False, True])
    idx = torch.tensor([[0, 0, 0, 1, 1, 2, 2, 2], [1] * G, [0, 2] * 4])
    counts = np.array([np.bincount(row, minlength=3) for row in idx.numpy()])
    for overlap in (0., .8):
        x = features(overlap)
        theta = torch.tensor([[.2, -.3, 1.2], [-1., .4, 1.], [.2, 1., -.4]],
                             dtype=torch.float64, requires_grad=True)
        lp0 = torch.from_numpy(np.log(REFERENCE))
        lp = (lp0 + theta @ torch.from_numpy(x.T)).log_softmax(dim=1)
        sampled = lp.gather(1, idx)
        ratio = sampled - lp0[idx]
        rewards = torch.from_numpy(REWARD)[idx]
        adv = (rewards - rewards.mean(1, keepdim=True)) / (rewards.std(1, keepdim=True) + 1e-4)
        surrogate = (adv * sampled - .1 * (ratio + (-ratio).exp() - 1)).mean(dim=1).sum()
        measured, = torch.autograd.grad(surrogate, theta)
        actual = gradient(policy(theta.detach().numpy(), x), counts, x, .1)
        np.testing.assert_allclose(actual, measured.numpy(), rtol=0, atol=2e-12)

        # Exercise the first discovery update after a nonempty Adam history.
        # The reference optimizer keeps its own moments across the KL switch.
        group0 = np.array([.15, .25, .35, .45, .55, .65, .95, .97])
        group1 = np.array([.15, .25, .35, .45, .55, .65, .75, 1. - 1e-12])
        groups = np.stack([group0, group0, group1])[:, None, :]
        first, _, batch, fork, _, _ = discover(x, .001, groups)
        assert first.item() == 3
        params = torch.zeros(3, dtype=torch.float64, requires_grad=True)
        reference_optim = torch.optim.Adam([params], lr=LR, maximize=True)
        state = tuple(part.copy() for part in fork)
        for i, uniforms in enumerate(groups):
            logp = (lp0 + torch.from_numpy(x) @ params).log_softmax(dim=0)
            ids = np.searchsorted(logp.detach().exp().numpy().cumsum(), uniforms[0])
            chosen = logp[ids]
            ratio = chosen - lp0[ids]
            reward = torch.from_numpy(REWARD[ids])
            advantage = (reward - reward.mean()) / (reward.std() + 1e-4)
            kl = .001 if i < 2 else .1
            reference_optim.zero_grad()
            (advantage * chosen - kl * (ratio + (-ratio).exp() - 1)).mean().backward()
            if i == 2:
                np.testing.assert_allclose(state[0][0], params.detach().numpy(), atol=1e-12, rtol=0)
                np.testing.assert_array_equal(batch[0], np.bincount(ids, minlength=3))
                update(state, gradient(policy(state[0], x), batch, x, kl))
            reference_optim.step()
        np.testing.assert_allclose(state[0][0], params.detach().numpy(), atol=1e-12, rtol=0)


def save_csv(name, rows):
    with (RESULTS / name).open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=SEED)
    seed = parser.parse_args().seed
    check_implementation()
    # Independent streams for the two stages, common uniform draws across
    # treatments within each stage. The post stream is indexed by time since discovery.
    pre_seed, post_seed = np.random.SeedSequence(seed).spawn(2)
    pre_draws = np.random.default_rng(pre_seed).random((HORIZON, PATHS, G))
    post_draws = np.random.default_rng(post_seed).random((POST_HORIZON - 1, PATHS, G))
    pre_rows, post_rows = [], []
    for model, overlap in (("tabular", 0.), ("shared", .8)):
        x = features(overlap)
        expected_first = sample_counts(np.tile(REFERENCE, (PATHS, 1)), pre_draws[0])[:, 2]
        for pre_kl in KL_VALUES:
            first, raw_first, batch, fork, p, exposure = discover(x, pre_kl, pre_draws)
            ids = np.flatnonzero(first)
            assert np.array_equal(first == 1, (expected_first > 0) & (expected_first < G))
            assert np.array_equal(fork[3][ids], first[ids] - 1)
            np.testing.assert_allclose(policy(fork[0][ids], x)[:, 2], p[ids], rtol=0, atol=1e-14)
            for i in range(PATHS):
                pre_rows.append(dict(model=model, path=i, pre_kl=pre_kl,
                                     first_sample=raw_first[i] or None, discovery=first[i] or None,
                                     observed_groups=first[i] or HORIZON,
                                     expected_missed_draws=exposure[i], last_preupdate_mass=p[i],
                                     discovery_miss_count=batch[i, 2] if first[i] else None))
            for post_kl in KL_VALUES:
                confirmed, snapshots = establish(x, post_kl, fork, ids, batch, post_draws)
                for j, i in enumerate(ids):
                    post_rows.append(dict(model=model, path=i, pre_kl=pre_kl, discovery=first[i],
                                          post_kl=post_kl, confirmed_05=confirmed[j, 0] or None,
                                          confirmed_10=confirmed[j, 1] or None,
                                          confirmed_20=confirmed[j, 2] or None,
                                          **{f"mass_{t}": vals[j] for t, vals in snapshots.items()}))
    suffix = "" if seed == SEED else f"_{seed}"
    save_csv(f"miss_pilot_discovery{suffix}.csv", pre_rows)
    save_csv(f"miss_pilot_establishment{suffix}.csv", post_rows)
    print(f"Saved {len(pre_rows)} discovery paths and {len(post_rows)} post-discovery branches.")


if __name__ == "__main__":
    main()
