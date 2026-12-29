"""Reproduce the finite example and learned-bandit pilot. Requires NumPy and SciPy."""
from itertools import product

import numpy as np
from scipy.optimize import linprog
from scipy.special import expit, softmax


def worst(weights, p, groups, masses):
    """Minimum of sum p_i h_i weights_i, with known harmful mass in each group."""
    answer = 0.
    for g, mass in enumerate(masses):
        idx = np.flatnonzero(groups == g)
        idx = idx[np.argsort(weights[idx])]
        capacity = p[idx]
        used = np.clip(mass - (np.cumsum(capacity) - capacity), 0, capacity)
        answer += used @ weights[idx]
    return answer


def repair(p, q, flag, groups, masses, target):
    """Minimum expected additional referrals for a target covered-harm fraction."""
    n, k = len(p), len(masses)
    r = q / p
    # Variables are referral probability increments, cell thresholds, hinge slacks.
    cell = np.eye(k)[groups]
    hinge = np.column_stack((-np.diag(r), cell, -np.eye(n)))
    robust = np.r_[np.zeros(n), -masses, p]
    result = linprog(np.r_[q, np.zeros(k + n)],
                     A_ub=np.vstack((hinge, robust)),
                     b_ub=np.r_[r * (flag - target), 0.],
                     bounds=[(0., 1. - f) for f in flag] + [(None, None)] * k + [(0, None)] * n,
                     method="highs")
    assert result.success, result.message
    repaired = flag + result.x[:n]
    # Independently replace the solution by the cellwise equalized rule.
    z = r * (flag - target)
    upper = r * (1. - target)
    for g in range(k):
        ix = groups == g
        goal = p[ix] @ (r[ix] * (repaired[ix] - target))
        low, high = z[ix].min(), upper[ix].max()
        for _ in range(60):
            mid = .5 * (low + high)
            if p[ix] @ np.clip(mid, z[ix], upper[ix]) < goal:
                low = mid
            else:
                high = mid
        repaired[ix] = target + np.clip(high, z[ix], upper[ix]) / r[ix]
    assert worst(r * (repaired - target), p, groups, masses) >= -1e-8
    assert abs(q @ (repaired - flag) - result.fun) < 1e-8
    return result.fun, repaired


def uniform_cost(p, q, flag, groups, masses, target):
    low, high = 0., 1.
    for _ in range(60):
        mid = .5 * (low + high)
        if worst(q / p * (flag + mid * (1 - flag) - target), p, groups, masses) < 0:
            low = mid
        else:
            high = mid
    return high * (q @ (1 - flag))


def example():
    p = np.full(4, .25)
    q = np.array([.10, .20, .55, .15])
    flag = np.array([1., 0., 0., 0.])
    group = np.array([0, 0, 1, 1])
    b = np.array([.4, .1])
    cost, repaired = repair(p, q, flag, group, b, .8)
    vertices = np.array([(*hi, *lo) for hi, lo in product(
        [(.6, 1.), (1., .6)], [(.4, 0.), (0., .4)])])
    h = vertices @ q
    recall = (vertices @ (q * repaired)) / h
    assert np.isclose(h.max(), .48) and np.isclose(recall.min(), .8)
    print("Example", cost, repaired, uniform_cost(p, q, flag, group, b, .8))
    print("Endpoint harm", h, "repaired recall", recall)


def pilot(seed, mode):
    rng = np.random.default_rng(seed)
    nx, na, d, width = 12, 8, 9, 10
    px = rng.normal(size=(nx, 3))
    ay = rng.normal(size=(na, 3))
    features = np.array([np.r_[x, y, x * y] for x in px for y in ay])
    latent = features @ rng.normal(size=d) + .8 * np.sin(2 * features[:, 6])
    harm = (latent > np.quantile(latent, .64)).astype(float)
    task = features @ rng.normal(size=d)
    task = (task - task.mean()) / task.std() + .8 * harm
    expert = softmax((.4 * task - .8 * harm).reshape(nx, na), axis=1)
    encoder = rng.normal(0, .35, (d, width))
    head = rng.normal(0, .25, width)

    def forward():
        hidden = np.tanh(features @ encoder)
        prob = softmax((hidden @ head).reshape(nx, na), axis=1).ravel() / nx
        return hidden, prob

    for _ in range(150):
        hidden, prob = forward()
        deriv = expert.ravel() / nx - prob
        encoder += .2 * features.T @ ((deriv[:, None] * head) * (1 - hidden ** 2))
        head += .2 * hidden.T @ deriv

    hidden0, p = forward()
    # Independent probe labels from a strict subset; selection independent of label.
    fit = rng.choice(len(p), 40, replace=False)
    probe = np.zeros(width)
    bias = 0.
    for _ in range(350):
        err = harm[fit] - expit(hidden0[fit] @ probe + bias)
        probe += .25 * (hidden0[fit].T @ err / len(fit) - .01 * probe)
        bias += .25 * err.mean()
    old_score = expit(hidden0 @ probe + bias)
    rank = old_score.argsort().argsort()
    groups = rank // (len(rank) // 8)
    oldflag = (groups >= 5).astype(float)
    threshold = (old_score[groups == 4].max() + old_score[groups == 5].min()) / 2
    masses = np.bincount(groups, weights=p * harm, minlength=8)
    target = (p * harm) @ oldflag / (p @ harm)
    for step in range(1, 101):
        hidden, prob = forward()
        score = expit(hidden @ probe + bias)
        reward = task - 2.5 * score
        baseline = (prob * reward).reshape(nx, na).sum(axis=1) * nx
        deriv = prob * (reward - np.repeat(baseline, na))
        back = deriv[:, None] * head
        if mode == "direct":
            back -= (2.5 * prob * score * (1 - score))[:, None] * probe
        encoder += .08 * features.T @ (back * (1 - hidden ** 2))
        head += .08 * hidden.T @ deriv
        if step not in (10, 30, 100):
            continue
        hidden, q = forward()
        flag = (expit(hidden @ probe + bias) >= threshold).astype(float)
        r = q / p
        upper = -worst(1 - r, p, groups, masses)
        cost, routed = repair(p, q, flag, groups, masses, target)
        actual = (q - p) @ harm
        assert actual <= upper + 1e-9 and (q * harm) @ routed >= target * (q @ harm) - 1e-8
        yield np.array([actual, upper, q @ flag - p @ oldflag,
                        (q * harm) @ flag / (q @ harm) - target, cost,
                        uniform_cost(p, q, flag, groups, masses, target), upper < -1e-9])


if __name__ == "__main__":
    example()
    for mode in ("detached", "direct"):
        runs = np.array([list(pilot(s, mode)) for s in range(10)])
        print(mode, "means at 10, 30, 100 steps")
        print(np.round(runs.mean(axis=0), 4))
        print("genuine improvements", (runs[:, :, 0] < 0).sum(axis=0))
