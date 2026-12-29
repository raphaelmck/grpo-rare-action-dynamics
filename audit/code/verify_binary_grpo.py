"""Reproduce the finite-group binary GRPO note. Requires NumPy and SciPy.

Run python audit/code/verify_binary_grpo.py from the project directory.
Add --testbed to also compare with the audit's anchoring_atlas_loss.m_group.
"""

import argparse
from itertools import combinations_with_replacement
from math import exp, factorial, prod

import numpy as np
from scipy.optimize import brentq
from scipy.special import expit, logit
from scipy.stats import binom


def reward_coefficients(group, offset_ratio):
    successes = np.arange(1, group)
    std = np.sqrt(successes * (group - successes) / (group * (group - 1)))
    return (group - 1) / (group * (std + offset_ratio))


def bernstein(coefficients, p):
    degree = len(coefficients) - 1
    return coefficients @ binom.pmf(np.arange(degree + 1), degree, p)


def turning_coefficients(c):
    """Bernstein coefficients of p(1-p)L'(p), including its zero endpoints."""
    n = len(c) - 1
    k = np.arange(1, n + 1)
    return np.r_[0.0, k * (n + 1 - k) * np.diff(c) / (n + 1), 0.0]


def sign_changes(values):
    signs = np.sign(values[values != 0])
    return np.count_nonzero(np.diff(signs))


def table_row(group, kappa, example_q=None):
    c = reward_coefficients(group, 1e-4)
    turning = turning_coefficients(c)
    derivative = (len(turning) - 1) * np.diff(turning)
    # Descartes' rule gives at most two interior critical points. Antisymmetry
    # and the sign change on the right locate both and give the global maximum.
    assert sign_changes(derivative) == 2
    assert bernstein(derivative, 0.5) > 0 and derivative[-1] < 0
    peak = brentq(lambda p: bernstein(derivative, p), 0.5, 1.0)
    critical = bernstein(turning, peak)
    if kappa >= critical:
        return critical, None

    assert sign_changes(turning - kappa) == 2

    def turn(p):
        return bernstein(turning, p) - kappa

    a = brentq(turn, 0.5, peak)
    b = brentq(turn, peak, 1.0)

    def h(p):
        return logit(p) - bernstein(c, p) / kappa

    lower, upper = expit(h(b)), expit(h(a))
    q = example_q if example_q is not None else exp((np.log(lower) + np.log(upper)) / 2)
    assert lower < q < upper
    # Solve in log odds so roots close to 1 do not lose their residual precision.
    # Since L is a convex combination of c, logit(q)+max(c)/kappa bounds any root.
    def residual(t):
        return kappa * (logit(q) - t) + bernstein(c, expit(t))

    breaks = [logit(q), logit(a), logit(b), logit(q) + max(c) / kappa + 1]
    roots = [expit(brentq(residual, left, right)) for left, right in zip(breaks, breaks[1:])]
    k3 = brentq(lambda p: p * (1 - p) * bernstein(c, p) - kappa * (p - q), q, 1)
    return critical, (lower, upper, q, roots, k3)


def verify_gradient(with_testbed):
    # Compute each group's actual sample std from its members. This side of
    # the comparison uses neither the binary L formula nor its derivative.
    if with_testbed:
        import anchoring_atlas_loss as testbed
    rng = np.random.default_rng(291)
    high = np.array([0, 1, 0, 1])
    largest = testbed_error = 0.0
    cases = 0
    for group in (2, 3, 4, 8, 16):
        draws = np.array(list(combinations_with_replacement(range(len(high)), group)))
        counts = np.stack([(draws == i).sum(axis=1) for i in range(len(high))], axis=1)
        multiplicities = [factorial(group) // prod(factorial(n) for n in row) for row in counts]
        if with_testbed:
            testbed.G = group
            testbed._COMP_CACHE.clear()  # The testbed normally holds G fixed.
        for gap in (1.0, 0.001):
            rewards = gap * high[draws]
            centered = rewards - rewards.mean(axis=1, keepdims=True)
            advantages = centered / (rewards.std(axis=1, ddof=1, keepdims=True) + 1e-4)
            realized = np.stack([(advantages * (draws == i)).mean(axis=1)
                                 for i in range(len(high))], axis=1)
            c = reward_coefficients(group, 1e-4 / gap)
            for _ in range(15):
                pi = rng.dirichlet(np.ones(len(high)))
                weights = multiplicities * np.prod(pi ** counts, axis=1)
                p = pi @ high
                predicted = bernstein(c, p) * pi * (high - p)
                largest = max(largest, np.max(np.abs(weights @ realized - predicted)))
                if with_testbed:
                    measured = testbed.m_group(pi, gap * high)
                    testbed_error = max(testbed_error, np.max(np.abs(measured - predicted)))
                cases += 1
    assert max(largest, testbed_error) < 1e-11
    print(f"{cases} four-action comparisons, maximum coordinate error {largest:.3g}")
    if with_testbed:
        print(f"Maximum coordinate error against the testbed {testbed_error:.3g}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--testbed", action="store_true")
    verify_gradient(parser.parse_args().testbed)
    print("G   kappa    critical    q_lower    q_upper     q_used     exact equilibria              k3")
    for group, kappa, q in [(4, .04, None), (8, .1, None), (16, .04, None),
                            (16, .4, .01), (64, 1., None)]:
        critical, row = table_row(group, kappa, q)
        if row is None:
            print(f"{group:2d}  {kappa:5g}  {critical:9.6f}  unique for all references")
            continue
        lower, upper, q_used, roots, k3 = row
        print(f"{group:2d}  {kappa:5g}  {critical:9.6f}  {lower:.4g}  {upper:.4g}  {q_used:.4g}"
              f"  {roots[0]:.6f}, {roots[1]:.6f}, {roots[2]:.15g}  {k3:.6f}")
        if group == 16 and kappa == .4:
            assert np.allclose(roots, [.522502407, .882024996, .987236904], atol=1e-8, rtol=0)
            assert abs(k3 - .835911423) < 1e-8
            positive = np.flatnonzero(turning_coefficients(reward_coefficients(group, 1e-4)) > kappa)
            assert positive.tolist() == [11, 12, 13, 14]

    offsets = (0, 1e-4, .01, 1, 10)
    for group in range(4, 201):
        for offset in offsets:
            x = np.arange(1, group) / group
            high_advantage = (1 - x) / (np.sqrt(group * x * (1 - x) / (group - 1)) + offset)
            assert np.all(np.diff(np.r_[high_advantage, 0.0]) < 0)
            coefficients = turning_coefficients(reward_coefficients(group, offset))
            # The right half starts at the central zero or the first positive
            # coefficient and ends at zero. Allow weak unimodality.
            right = coefficients[len(coefficients) // 2:]
            peak = np.argmax(right)
            assert np.all(np.diff(right[:peak + 1]) >= 0)
            assert np.all(np.diff(right[peak:]) <= 0)
    print("Right-half Bernstein coefficients unimodal on the 197 x 5 grid.")


if __name__ == "__main__":
    main()
