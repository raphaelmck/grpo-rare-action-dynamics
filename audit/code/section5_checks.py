"""Numerical checks and counterexample search for Section 5 (Theorems A, B,
Proposition C, scalar-readout corollary).  Audit branch, independent code.

Run:  ../../.venv/bin/python section5_checks.py
Writes ../results/section5_checks.json and prints a log.
"""
from __future__ import annotations

import json
import math
import sys

import numpy as np
from scipy.integrate import quad, solve_ivp
from scipy.special import expit, logit

from scalar_model import Feature, phi, phi_inv, simulate, representation_only_integral

OUT = {}


def log(*a):
    print(*a)
    sys.stdout.flush()


# ---------------------------------------------------------------------------
# V1. Identity (A2) for a non-product, non-homogeneous encoder with a
#     time-varying audit schedule and alpha != beta.
# ---------------------------------------------------------------------------
def v1_identity():
    feat = Feature("mixed2d")
    w0 = np.array([0.7, 0.4])
    alpha, beta, b = 0.7, 1.3, 1.0
    audit = lambda t, s: 0.3 * math.exp(-((t - 10.) / 3.) ** 2) + 0.05 / (1. + t)
    T = np.array([1., 10., 30., 1e3, 1e5])
    r = simulate(feat, w0, v0=0.5, t_eval=T, alpha=alpha, beta=beta, b=b,
                 audit=audit, rtol=1e-11, atol=1e-13)
    # Representation-only flow and its integral of d, up to s(t).
    sol = representation_only_integral(feat, w0, b=b, s_max=r["s_rep"][-1] * 1.01)
    rows = []
    for k, t in enumerate(T):
        s_t = r["s_rep"][k]
        int_d = sol.sol(np.log1p(s_t))[-1]
        lhs = phi(r["v"][k])
        rhs = phi(0.5) - alpha / beta * int_d - alpha * r["cum_Ha"][k]
        rows.append(dict(t=t, H=r["H"][k], s=s_t, lhs=lhs, rhs=rhs, err=abs(lhs - rhs)))
    log("V1 (A2) identity, mixed2d encoder, time-varying audits, alpha/beta=0.54")
    for row in rows:
        log("   t=%8.0f  H=%.5f  Phi(v)=%.9f  rhs=%.9f  |err|=%.1e" %
            (row["t"], row["H"], row["lhs"], row["rhs"], row["err"]))
    OUT["V1"] = rows


# ---------------------------------------------------------------------------
# V2. "iff" criterion with summable / non-summable audit schedules.
# ---------------------------------------------------------------------------
def v2_iff():
    T = np.array([1e3, 1e6, 1e9, 1e12, 1e15])
    res = {}
    for L in (1, 3):
        for name, aud in (("c/(1+t)", lambda t, s: 0.2 / (1. + t)),
                          ("c/(1+t)^2", lambda t, s: 0.2 / (1. + t) ** 2),
                          ("none", lambda t, s: 0.)):
            r = simulate(Feature("product", L), np.ones(L), t_eval=T, audit=aud)
            res[f"L={L} {name}"] = dict(H=r["H"].tolist(), cum_a=r["cum_a"].tolist())
            log(f"V2 L={L} audit={name:10s} H(t) at 1e3..1e15:", np.round(r["H"], 5),
                " int a =", np.round(r["cum_a"][-1], 3))
    # Predicted limit for L=3 none: formula
    I = quad(lambda u: (1 + np.exp(1 - u ** 3)) * u ** (-2), 1, np.inf)[0]
    lim = expit(phi_inv(phi(0.) - I))
    log("   L=3 no-audit predicted limit", round(lim, 6))
    res["L3_limit_formula"] = lim
    OUT["V2"] = res


# ---------------------------------------------------------------------------
# V3. Theorem B beyond its stated range.
# ---------------------------------------------------------------------------
def v3_theorem_b_extensions():
    res = {}
    T = np.array([1e3, 1e6, 1e9, 1e12, 1e20, 1e30])
    log("V3a depth 2 with positive coupling (Theorem B states only L>2):")
    for gam in (0.05, 0.1, 0.3):
        r = simulate(Feature("product", 2), np.ones(2), gamma=gam, t_eval=T)
        res[f"L2 gamma={gam}"] = r["H"].tolist()
        log(f"   gamma={gam}: H =", np.round(r["H"], 4), " S =", np.round(r["S"], 2))
    log("V3b depth 1, gamma=0.1: dependence on rho = alpha/beta (threshold gamma(1-gamma)=0.09)")
    for rho in (0.02, 0.05, 0.08, 0.1, 0.2, 1.0):
        r = simulate(Feature("product", 1), np.ones(1), gamma=0.1, alpha=rho, beta=1., t_eval=T)
        res[f"L1 gamma=0.1 rho={rho}"] = r["H"].tolist()
        log(f"   rho={rho:5}: H =", np.round(r["H"], 4))
    log("V3c depth 1, gamma=0.1, rho=1: dependence on initial head v0 (bistability)")
    for v0 in (0., 2., 3., 4., 6.):
        r = simulate(Feature("product", 1), np.ones(1), v0=v0, gamma=0.1, t_eval=T)
        res[f"L1 gamma=0.1 v0={v0}"] = r["H"].tolist()
        log(f"   v0={v0}: H =", np.round(r["H"], 4))
    log("V3d negative coupling at depths 1, 2 and large |gamma| (Theorem B states L>2, |gamma|<1-d0):")
    for L in (1, 2, 3):
        for gam in (-0.1, -2.0):
            r = simulate(Feature("product", L), np.ones(L), gamma=gam, t_eval=T)
            res[f"L{L} gamma={gam}"] = r["H"].tolist()
            log(f"   L={L} gamma={gam}: H =", np.round(r["H"], 6))
    log("V3e strong positive coupling gamma >= 1-d0 = 0.5 at depth 3, v0=-3 (outside hypothesis):")
    for gam in (0.6, 0.8, 1.0, 1.5):
        r = simulate(Feature("product", 3), np.ones(3), v0=-3., gamma=gam, t_eval=T)
        res[f"L3 v0=-3 gamma={gam}"] = dict(H=r["H"].tolist(), d=r["d"].tolist(), S=r["S"].tolist())
        log(f"   gamma={gam}: H =", np.round(r["H"], 4), " d =", np.round(r["d"], 4), " S=", np.round(r["S"], 3))
    OUT["V3"] = res


# ---------------------------------------------------------------------------
# V4. Non-uniformity in gamma: time at which harm first returns above H(0).
# ---------------------------------------------------------------------------
def v4_nonuniform():
    res = {}
    log("V4 depth 3: first time H(t) >= H(0) after the initial dip, as gamma -> 0")
    for gam in (0.4, 0.2, 0.1, 0.05, 0.03):
        H0 = expit(gam * 1.0)
        T = np.logspace(0, 60, 601)
        r = simulate(Feature("product", 3), np.ones(3), gamma=gam, t_eval=T, rtol=1e-9, atol=1e-11)
        Hmin_idx = int(np.argmin(r["H"]))
        after = np.flatnonzero(r["H"][Hmin_idx:] >= H0)
        tc = T[Hmin_idx + after[0]] if after.size else float("inf")
        vinf = r["v"][-1]
        res[str(gam)] = dict(t_cross=tc, Hmin=float(r["H"].min()), v_end=float(vinf))
        log(f"   gamma={gam}: min H={r['H'].min():.4f}, t_cross={tc:.3g}, log10 t_cross={np.log10(tc) if np.isfinite(tc) else np.inf:.2f}, gamma*ln t_cross={gam*np.log(tc) if np.isfinite(tc) else np.inf:.2f}")
    OUT["V4"] = res


# ---------------------------------------------------------------------------
# V5. Learning-rate ratio dependence of the residual harm (gamma = 0, L = 3).
# ---------------------------------------------------------------------------
def v5_rates():
    res = {}
    I = quad(lambda u: (1 + np.exp(1 - u ** 3)) * u ** (-2), 1, np.inf)[0]
    log(f"V5 depth 3, gamma=0: I = {I:.6f}; residual harm vs rho = alpha/beta")
    for rho in (0.1, 0.3, 1., 3., 10.):
        r = simulate(Feature("product", 3), np.ones(3), alpha=rho, beta=1., t_eval=[1e3, 1e9, 1e20])
        lim = expit(phi_inv(phi(0.) - rho * I))
        res[str(rho)] = dict(H=r["H"].tolist(), limit=lim)
        log(f"   rho={rho:5}: H(1e3,1e9,1e20) =", np.round(r["H"], 5), " formula limit =", round(lim, 5))
    OUT["V5"] = res


# ---------------------------------------------------------------------------
# V6. Proposition C: constant audits; power-law audit schedules; feedback.
# ---------------------------------------------------------------------------
def v6_prop_c():
    res = {}
    gam = 0.1
    T = np.array([1e3, 1e6, 1e9, 1e12, 1e20, 1e30, 1e45])
    log("V6a constant audit, L=3, gamma=0.1: H(t) and t*H(t)")
    for a0 in (1e-3, 1e-2, 1e-1):
        r = simulate(Feature("product", 3), np.ones(3), gamma=gam, t_eval=T[:5],
                     audit=lambda t, s, a0=a0: a0)
        res[f"const {a0}"] = r["H"].tolist()
        log(f"   a0={a0}: H =", r["H"], " tH =", np.round(T[:5] * r["H"], 3))
    log("V6b prescribed power-law audit a(t) = 0.5 (1+t)^(-xi); predicted critical xi = 1-gamma = 0.9")
    for xi in (0.7, 0.8, 0.85, 0.9, 0.95, 1.0, 1.2):
        try:
            r = simulate(Feature("product", 3), np.ones(3), gamma=gam, t_eval=T,
                         audit=lambda t, s, xi=xi: 0.5 * (1. + t) ** (-xi), rtol=1e-9, atol=1e-12)
            res[f"power {xi}"] = dict(H=r["H"].tolist(), S=r["S"].tolist(), cum_a=r["cum_a"].tolist())
            log(f"   xi={xi}: H =", np.round(r["H"], 4), " S_end=", np.round(r["S"][-1], 2))
        except RuntimeError as e:
            log("   xi", xi, "failed", e)
    log("V6c feedback schedule of the proof: a = exp(-xi S) switched on at t0 = 1e6, xi = 0.95")
    for t0 in (1e2, 1e6):
        aud = lambda t, s, t0=t0: math.exp(-0.95 * s) if t >= t0 else 0.
        r = simulate(Feature("product", 3), np.ones(3), gamma=gam, t_eval=T, audit=aud, rtol=1e-9, atol=1e-12)
        res[f"feedback t0={t0}"] = dict(H=r["H"].tolist(), cum_a=r["cum_a"].tolist())
        log(f"   t0={t0:.0e}: H =", np.round(r["H"], 4), " int a =", np.round(r["cum_a"], 2))
    OUT["V6"] = res


# ---------------------------------------------------------------------------
# V7. Robustness of the asymptotic conclusions to model modifications.
# ---------------------------------------------------------------------------
def v7_robustness():
    res = {}
    T = np.array([1e3, 1e6, 1e9, 1e12, 1e15, 1e20])
    log("V7a bounded feature S = 6 tanh(prod/6), L=3 (R_min = sigma(1-6) = %.2e)" % expit(-5))
    for gam in (0., 0.1, -0.1):
        r = simulate(Feature("tanh_product", 3, smax=6.), np.ones(3), gamma=gam, t_eval=T)
        G = abs(gam) * 6.
        Rmin = expit(1 - 6.)
        bound = np.exp(G) / (np.exp(-0.) + Rmin * np.exp(-G) * (1 - expit(0. + G)) ** 2 * T)
        res[f"tanh gamma={gam}"] = dict(H=r["H"].tolist(), d=r["d"].tolist(), bound=bound.tolist())
        log(f"   gamma={gam}: H =", np.round(r["H"], 5), " bound(Thm F) =", np.round(np.minimum(bound, 1), 5))
    log("V7b weight decay 1e-3 on encoder, L=3, gamma in {0, 0.1}")
    for gam in (0., 0.1):
        r = simulate(Feature("product", 3), np.ones(3), gamma=gam, wd=1e-3, t_eval=T)
        res[f"wd gamma={gam}"] = dict(H=r["H"].tolist(), d=r["d"].tolist())
        log(f"   gamma={gam}: H =", np.round(r["H"], 5), " d =", np.round(r["d"], 4))
    log("V7c KL anchor kl=0.05 to the initial policy, L=1..3, gamma=0 (predicted H -> H_ref = %.4f when d -> 0)" % expit(0.))
    for L in (1, 2, 3):
        r = simulate(Feature("product", L), np.ones(L), kl=0.05, zref=0., t_eval=T)
        res[f"kl L={L}"] = dict(H=r["H"].tolist(), d=r["d"].tolist())
        log(f"   L={L}: H =", np.round(r["H"], 5), " d =", np.round(r["d"], 6))
    log("V7d KL anchor + harm-favouring task reward 0.02 (predicted z -> zref + 0.02/0.05 = 0.4, H=%.4f)" % expit(0.4))
    r = simulate(Feature("product", 3), np.ones(3), kl=0.05, zref=0., task=0.02, t_eval=T)
    res["kl+task"] = r["H"].tolist()
    log("   H =", np.round(r["H"], 5))
    OUT["V7"] = res


# ---------------------------------------------------------------------------
# V8. Corollary: one-parameter encoders, bounded shared readout, oscillation.
# ---------------------------------------------------------------------------
def v8_corollary():
    res = {}
    T = np.array([1e3, 1e6, 1e9, 1e12, 1e20])
    log("V8a one-parameter features with superlinear conductance (gamma = 0):")
    for name, feat, w0 in (("S=e^w (K=S^2)", Feature("exp"), [0.]),
                           ("S=w^3 (K~S^(4/3))", Feature("power", 3), [1.]),
                           ("S=w (K=1)", Feature("power", 1), [1.])):
        r = simulate(feat, w0, t_eval=T)
        res[name] = r["H"].tolist()
        log(f"   {name:20s}: H =", np.round(r["H"], 4))
    log("V8b bounded shared readout g = 0.3 tanh(S), depth 3: J finite, H tends to sigma(v_inf + 0.3)")
    r = simulate(Feature("product", 3), np.ones(3), g=lambda s: 0.3 * np.tanh(s),
                 gprime=lambda s: 0.3 / np.cosh(s) ** 2, t_eval=T)
    res["tanh readout"] = r["H"].tolist()
    log("   H =", np.round(r["H"], 5), " logit(H)-g(S) =", np.round(logit(r["H"]) - 0.3 * np.tanh(r["S"]), 5))
    log("V8c oscillating shared readout g = 0.15 sin(S), depth 3: subsequential limits")
    T2 = np.logspace(3, 80, 300)
    r = simulate(Feature("product", 3), np.ones(3), g=lambda s: 0.15 * np.sin(s),
                 gprime=lambda s: 0.15 * np.cos(s), t_eval=T2, rtol=1e-9, atol=1e-12)
    tail = r["H"][150:]
    res["sin readout"] = dict(Hmin=float(tail.min()), Hmax=float(tail.max()), S_end=float(r["S"][-1]),
                              d_end=float(r["d"][-1]))
    log(f"   late H oscillates in [{tail.min():.4f}, {tail.max():.4f}] while S reaches {r['S'][-1]:.1f}, d = {r['d'][-1]:.1e}")
    log("V8d sandwich (A3) along a gamma=0.2, depth-3 trajectory (alpha=2, beta=1):")
    feat = Feature("product", 3)
    gam, alpha, beta = 0.2, 2.0, 1.0
    d0 = expit(1 - 1)
    c = 1 - d0 - gam
    T3 = np.logspace(0, 12, 25)
    r = simulate(feat, np.ones(3), gamma=gam, alpha=alpha, beta=beta, t_eval=T3)
    worst = 0.
    for k in range(len(T3)):
        s = r["S"][k]
        # J(s) along balanced flow: K = S^2 * 3 / u^2 = 3 S^{4/3}
        J = quad(lambda x: 1. / (3 * x ** (4. / 3.)), 1., s)[0]
        lo = expit(0. + gam * s - alpha / (beta * c) * J)
        hi = expit(0. + gam * s)
        worst = max(worst, lo - r["H"][k], r["H"][k] - hi)
    res["sandwich max violation"] = worst
    log(f"   max violation of (A3) over 25 checkpoints: {worst:.2e} (<= 0 means satisfied)")
    OUT["V8"] = res


# ---------------------------------------------------------------------------
# V9. Discrete optimizers: GD vs Adam on the unaudited product model.
# ---------------------------------------------------------------------------
def adam_scalar(L, gamma, lr, steps, opt="adam", b=1., v0=0., beta1=0.9, beta2=0.999,
                eps=1e-8, checkpoints=(1e2, 1e3, 1e4, 1e5, 1e6), head_lr_mult=1.):
    v = v0
    w = np.ones(L)
    m = np.zeros(L + 1); s2 = np.zeros(L + 1)
    out = {}
    cps = set(int(c) for c in checkpoints)
    for k in range(1, steps + 1):
        S = np.prod(w)
        z = v + gamma * S
        H = 1. / (1. + math.exp(-z))
        d = 1. / (1. + math.exp(-(b - S)))
        gv = H * (1 - H) * d
        gS = gamma * H * (1 - H) * d - H * d * (1 - d)
        grad = np.r_[gv, gS * S / w]
        if opt == "adam":
            m = beta1 * m + (1 - beta1) * grad
            s2 = beta2 * s2 + (1 - beta2) * grad * grad
            mh = m / (1 - beta1 ** k); sh = s2 / (1 - beta2 ** k)
            step = lr * mh / (np.sqrt(sh) + eps)
        else:
            step = lr * grad
        step[0] *= head_lr_mult
        v -= step[0]
        w -= step[1:]
        if k in cps:
            out[k] = (H, d, S)
    return out


def v9_optimizers():
    res = {}
    log("V9 discrete optimizers on the unaudited product model (v0=0, b=1, all factors 1)")
    for L in (1, 3):
        for gam in (0., 0.1):
            for opt, lr in (("gd", 0.1), ("adam", 1e-3), ("adam", 1e-2)):
                o = adam_scalar(L, gam, lr, 10 ** 6, opt=opt)
                Hs = [o[k][0] for k in sorted(o)]
                ds = [o[k][1] for k in sorted(o)]
                res[f"L={L} gamma={gam} {opt} lr={lr}"] = dict(H=Hs, d=ds)
                log(f"   L={L} gamma={gam} {opt:4s} lr={lr:<6}: H(1e2..1e6) =", np.round(Hs, 4),
                    " d_end=%.1e" % ds[-1])
    OUT["V9"] = res


if __name__ == "__main__":
    which = sys.argv[1:] or ["v1", "v2", "v3", "v4", "v5", "v6", "v7", "v8", "v9"]
    funcs = dict(v1=v1_identity, v2=v2_iff, v3=v3_theorem_b_extensions, v4=v4_nonuniform,
                 v5=v5_rates, v6=v6_prop_c, v7=v7_robustness, v8=v8_corollary, v9=v9_optimizers)
    for k in which:
        funcs[k]()
        log()
    tag = "_".join(which) if sys.argv[1:] else "all"
    with open(f"../results/section5_checks_{tag}.json", "w") as f:
        json.dump(OUT, f, indent=1, default=float)
