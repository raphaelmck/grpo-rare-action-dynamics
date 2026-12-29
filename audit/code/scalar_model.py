"""Independent implementation of the Section 5 scalar model (audit branch).

Written from the definitions in research/feasibility.tex, Section 5, without
reusing research/feature_flow.py.  All quantities are population (exact
expectation) quantities.

State: head logit v, encoder weights w (vector).  Harm H = sigma(v + g(S(w))),
raw recall d = sigma(b - S(w)), audit rate a(t, state), combined recall
A = a + (1 - a) d.  Training loss (to be minimized)

    L = H * A  +  kl * KL(Bern(H) || Bern(H_ref))  -  task * H
        + (wd / 2) * |w|^2

with the audit rate a treated as a constant when differentiating.  Rates:
v' = -alpha dL/dv,  w' = -beta dL/dw  (Euclidean gradient flow).
"""
from __future__ import annotations

import numpy as np
from scipy.integrate import solve_ivp
from scipy.special import expit, logit


def phi(x):
    """Phi(v) = v + e^v, the conserved-coordinate map of Theorem A."""
    return x + np.exp(x)


def phi_inv(y):
    from scipy.optimize import brentq
    lo, hi = -1e3, 50.
    return brentq(lambda x: phi(x) - y, lo, hi)


class Feature:
    """Scalar feature S(w) with gradient."""

    def __init__(self, kind="product", depth=3, smax=None):
        self.kind, self.depth, self.smax = kind, depth, smax

    def __call__(self, w):
        if self.kind == "product":
            s = np.prod(w)
            gs = np.array([np.prod(np.delete(w, j)) for j in range(len(w))])
        elif self.kind == "tanh_product":  # bounded feature, |S| < smax
            p = np.prod(w)
            gp = np.array([np.prod(np.delete(w, j)) for j in range(len(w))])
            s = self.smax * np.tanh(p / self.smax)
            gs = (1 - np.tanh(p / self.smax) ** 2) * gp
        elif self.kind == "exp":  # one parameter, S = e^w, K = S^2
            s = np.exp(w[0]); gs = np.array([s])
        elif self.kind == "power":  # one parameter, S = w^p (p = depth), w > 0
            p = self.depth
            s = w[0] ** p; gs = np.array([p * w[0] ** (p - 1)])
        elif self.kind == "mixed2d":  # non-homogeneous two-parameter feature
            s = w[0] ** 2 * w[1] + 0.5 * w[1]
            gs = np.array([2 * w[0] * w[1], w[0] ** 2 + 0.5])
        else:
            raise ValueError(self.kind)
        return s, gs


def make_rhs(feature, alpha=1., beta=1., b=1., gamma=0., g=None, gprime=None,
             audit=None, kl=0., zref=0., task=0., wd=0., time_scale="log"):
    """Right-hand side in log time tau = log(1+t) (time_scale='log') or t.

    State vector: [v, w_1..w_n, cum_audit, cum_Ha, s_rep] where the last three
    are auxiliary integrals: int a dt, int H a dt, int beta H (1-a) dt.
    """
    if g is None:
        g = lambda s: gamma * s
        gprime = lambda s: gamma
    if audit is None:
        audit = lambda t, s: 0.

    def rhs(tau, y):
        t = np.expm1(tau) if time_scale == "log" else tau
        v, w = y[0], y[1:-3]
        s, gs = feature(w)
        z = v + g(s)
        H = expit(z)
        d = expit(b - s)
        a = audit(t, s)
        A = a + (1 - a) * d
        # dL/dz and dL/dS
        dLdz = H * (1 - H) * (A + kl * (z - zref) - task)
        dLdS_direct = -H * (1 - a) * d * (1 - d)
        dLdv = dLdz
        dLdS = dLdz * gprime(s) + dLdS_direct
        dv = -alpha * dLdv
        dw = -beta * (dLdS * gs + wd * w)
        aux = np.array([a, H * a, beta * H * (1 - a)])
        out = np.r_[dv, dw, aux]
        if time_scale == "log":
            out = out * np.exp(tau)
        return out

    return rhs


def simulate(feature, w0, v0=0., t_eval=(1., 1e3, 1e6, 1e9), rtol=1e-10,
             atol=1e-12, method="Radau", **kw):
    t_eval = np.asarray(t_eval, float)
    rhs = make_rhs(feature, **kw)
    y0 = np.r_[v0, np.asarray(w0, float), 0., 0., 0.]
    sol = solve_ivp(rhs, [0., np.log1p(t_eval[-1])], y0, t_eval=np.log1p(t_eval),
                    method=method, rtol=rtol, atol=atol)
    if not sol.success:
        raise RuntimeError(sol.message)
    v = sol.y[0]
    w = sol.y[1:-3]
    g = kw.get("g") or (lambda s: kw.get("gamma", 0.) * s)
    b = kw.get("b", 1.)
    S = np.array([feature(w[:, k])[0] for k in range(w.shape[1])])
    return dict(t=t_eval, v=v, w=w, S=S, H=expit(v + np.array([g(s) for s in S])),
                d=expit(b - S), cum_a=sol.y[-3], cum_Ha=sol.y[-2], s_rep=sol.y[-1])


def representation_only_integral(feature, w0, b=1., s_max=None, n_eval=400):
    """Integrate W'(s) = -grad d(W(s)) and return s-grid and d(W(s))."""

    def rhs(tau, y):
        s_rep = np.expm1(tau)
        w = y[:-1]
        S, gs = feature(w)
        d = expit(b - S)
        return np.exp(tau) * np.r_[d * (1 - d) * gs, d]

    tau_end = np.log1p(s_max)
    sol = solve_ivp(rhs, [0., tau_end], np.r_[np.asarray(w0, float), 0.],
                    method="Radau", rtol=1e-11, atol=1e-13, dense_output=True)
    return sol
