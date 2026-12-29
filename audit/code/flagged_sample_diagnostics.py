"""Paired omission of flagged-sample k3 and diagnostics on sampled weights."""
import numpy as np

import paired_miss_pilot as pilot


def follow(coefficients, x, fork, ids, batch, draws):
    state = tuple(part[ids].copy() for part in fork)
    pi = pilot.policy(state[0], x)
    streak = np.zeros(len(ids), dtype=int)
    established = np.zeros(len(ids), dtype=bool)
    missed_draws = np.zeros(len(ids), dtype=int)
    flagged_weights = []
    for step in range(1, len(draws) + 2):
        counts = batch[ids] if step == 1 else pilot.sample_counts(pi, draws[step - 2, ids])
        missed_draws[~established] += counts[~established, 2]
        if 401 <= step <= 600:
            # Weight sampled occurrences equally, including repeated flagged draws in a group.
            positive = counts[:, 1] > 0
            sampled = counts[positive]
            centered = pilot.REWARD - (sampled @ pilot.REWARD / pilot.G)[:, None]
            std = np.sqrt((sampled * centered**2).sum(axis=1) / (pilot.G - 1))
            advantage = centered[:, 1] / (std + 1e-4)
            penalty = coefficients[1] * (pilot.REFERENCE[1] / pi[positive, 1] - 1)
            flagged_weights.append(np.repeat(advantage + penalty, sampled[:, 1]))
        pilot.update(state, pilot.gradient(pi, counts, x, coefficients))
        pi = pilot.policy(state[0], x)
        streak = (streak + 1) * (pi[:, 2] >= .1)
        established |= streak >= pilot.PERSISTENCE
    weights = np.concatenate(flagged_weights)
    return established, np.median(weights), np.median(missed_draws[established])


def run(seed):
    pre_seed, post_seed = np.random.SeedSequence(seed).spawn(2)
    pre = np.random.default_rng(pre_seed).random((pilot.HORIZON, pilot.PATHS, pilot.G))
    post = np.random.default_rng(post_seed).random((pilot.POST_HORIZON - 1, pilot.PATHS, pilot.G))
    x = pilot.features(0.)
    first, _, batch, fork, _, _ = pilot.discover(x, .1, pre)
    ids = np.flatnonzero(first)
    arms = {"all": [.1, .1, .1], "flagged only": [0., .1, 0.],
            "all except flagged": [.1, 0., .1], "none": [0., 0., 0.]}
    outcomes = {}
    print(f"Seed {seed}, discovered {len(ids)}")
    for name, coefficients in arms.items():
        events, weight, draws = follow(np.array(coefficients), x, fork, ids, batch, post)
        outcomes[name] = events
        print(f"{name}: {events.sum()} established, median flagged coefficient {weight:.3f}, "
              f"median missed draws through confirmation among established paths {draws:g}")
    only = outcomes["flagged only"]
    full = outcomes["all"]
    print(f"Only full establishes: {sum(full & ~only)}. Only flagged-only establishes: {sum(only & ~full)}.")


if __name__ == "__main__":
    for seed in (pilot.SEED, 20261212):
        run(seed)
    from anchoring_atlas_loss import grpo_fixed_point

    for kl in pilot.KL_VALUES:
        stationary, residual = grpo_fixed_point(pilot.REFERENCE, pilot.REWARD, kl)
        if residual > 1e-8:
            raise ValueError(f"Expected-update residual {residual:g} at kappa {kl}")
        print(f"k3 expected-update root from reference, kappa {kl}: "
              f"missed mass {stationary[2]:.8f}, relative residual {residual:.3g}")
