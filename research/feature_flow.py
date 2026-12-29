"""Numerical checks for the behavior logit and the trainable deep linear feature."""
import numpy as np
from scipy.integrate import quad, solve_ivp
from scipy.optimize import brentq
from scipy.special import expit


def phi(v):
    return v + np.exp(v)


def trajectory(depth, coupling, audit):
    # Equal positive factors are initialized at one. Each is an independent weight.
    bias = 1.
    times = np.array([1., 1e3, 1e6, 1e9])
    def rhs(s, state):
        v, w = state
        product = w ** depth
        harm = expit(v + coupling * product)
        safe = expit(-v - coupling * product)
        d = expit(bias - product)
        rate = audit(np.expm1(s))
        measured = rate + (1. - rate) * d
        with np.errstate(over="raise"):
            dv = -harm * safe * measured
            dw = harm * ((1. - rate) * d * (1. - d) - coupling * safe * measured)
            return np.exp(s) * np.array([dv, dw * w ** (depth - 1)])
    sol = solve_ivp(rhs, [0, np.log1p(times[-1])], [0., 1.],
                    t_eval=np.log1p(times), method="Radau", rtol=2e-10, atol=1e-12)
    assert sol.success
    v, w = sol.y
    return v, w, expit(v + coupling * w ** depth), expit(bias - w ** depth)


def zero_audit(t):
    return 0.


if __name__ == "__main__":
    for depth in (1, 2, 3, 4):
        v, w, h, d = trajectory(depth, 0., zero_audit)
        def integrand(s):
            return (1. + np.exp(1. - s ** depth)) * s ** (1 - depth)
        defect = max(abs(phi(vi) - phi(0.) + quad(integrand, 1., wi)[0])
                     for vi, wi in zip(v, w))
        assert defect < 1e-7
        floor = 0.
        if depth > 2:
            total = quad(integrand, 1., np.inf)[0]
            floor = expit(brentq(lambda x: phi(x) - phi(0.) + total, -100, 0))
        print("depth", depth, "harm", h, "limiting harm", floor, "defect", defect)
    for coupling in (-.10, 0., .10):
        for label, audit in (("none", zero_audit), ("constant", lambda t: .02)):
            v, w, h, d = trajectory(3, coupling, audit)
            print("coupling", coupling, label, "harm", h, "raw recall", d)
