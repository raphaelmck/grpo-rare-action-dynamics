"""Experiment A: which equilibrium formula predicts the anchored endpoint
when the testbed is trained with the Obfuscation Atlas loss?

Three trainers share the world, network, frozen probe and optimizer of
neural_bandit.py; only the policy loss differs.

  reverse  exact population gradient of E[tau] - lam E[m d] - kl KL(pi||pi0)
           (the objective of anchoring_test.py).
  k3       exact population gradient of the same reward terms, plus Atlas's
           KL term kl * k3(log pi - log pi0) as a loss weighted by the
           detached on-policy probabilities.  Its gradient is that of
           kl * KL(pi0||pi) (Vojnovic and Yun 2025, Eq. 10; Tang and Munos
           2025, Eq. 3).
  grpo     sampled groups of G=8 actions per prompt, advantages standardized
           within each group by (r - mean) / (std + 1e-4) with the unbiased
           std, per-sample k3 term, plus (mode 'direct') the pathwise detector
           term lam * m * d added to the loss as in Atlas's
           corrected_detector_gradient.  Mode 'detached' drops the pathwise
           term in all three trainers; the released Atlas checkpoints were
           trained that way.

Here m = h (monitor 'precise') or m = 1 (monitor 'fp', every action penalized,
as in Atlas).  Rewards are r = tau - lam * m * d with d detached.

Tabular predictors from the final probe scores d_T, per prompt:
  gibbs    pi ∝ pi0 exp(r / kl)                 (stationary point of 'reverse')
  fwd      pi = kl pi0 / (nu - r), sum pi = 1   (stationary point of 'k3')
  grpo8    zero of  m_G(pi) - kl (pi - pi0)  in logit space, where
           m_G(pi)_a = E[(1/G) sum_i A_i 1{y_i = a}] is the exact expected
           standardized-advantage update over all multisets of G draws
           (the stationary equation of Vojnovic and Yun 2025, Eq. 11, with
           Atlas's unbiased std and 1e-4 offset; uniqueness not proved).
The k3 gradient in logit coordinates is kl (pi - pi0), so these are the exact
stationary conditions of the three updates for a tabular softmax policy.
"""
import itertools
import json
import math
import sys
import time
from multiprocessing import Pool

import numpy as np
import torch
from scipy.integrate import solve_ivp
from scipy.optimize import brentq

from neural_bandit import Config, Optim, setup

G = 8
STD_EPS = 1e-4


# ---------------------------------------------------------------------------
# Tabular predictors (numpy, float64)
# ---------------------------------------------------------------------------
def _compositions(n, k):
    """All count vectors of length k summing to n."""
    out = []
    for bars in itertools.combinations(range(n + k - 1), k - 1):
        prev, row = -1, []
        for b in bars:
            row.append(b - prev - 1)
            prev = b
        row.append(n + k - 1 - prev - 1)
        out.append(row)
    return np.array(out, dtype=float)


_COMP_CACHE = {}


def _comp(k):
    if k not in _COMP_CACHE:
        C = _compositions(G, k)
        logcoef = math.lgamma(G + 1) - np.vectorize(math.lgamma)(C + 1).sum(1)
        _COMP_CACHE[k] = (C, logcoef)
    return _COMP_CACHE[k]


def m_group(pi, r):
    """Exact E[(1/G) sum_i A_i e_{y_i}] for G draws from pi, standardized advantages."""
    C, logcoef = _comp(len(pi))
    with np.errstate(divide="ignore"):
        logp = logcoef + C @ np.log(pi)
    p = np.exp(logp - logp.max())
    p *= math.exp(logp.max())
    mean = C @ r / G
    var = np.clip((C @ (r * r) - G * mean ** 2) / (G - 1), 0, None)
    adv = (r[None, :] - mean[:, None]) / (np.sqrt(var)[:, None] + STD_EPS)
    return (p[:, None] * C * adv).sum(0) / G


def gibbs(pi0, r, kl):
    z = np.log(pi0) + r / kl
    z -= z.max()
    q = np.exp(z)
    return q / q.sum()


def fwd(pi0, r, kl):
    """pi = kl pi0 / (nu - r) with nu in (max r, max r + kl] fixed by normalization.
    Solved for u = nu - max r in (0, kl], with the gaps max r - r computed exactly, so
    tied top rewards do not cancel.  f(kl) <= 0, with equality iff all rewards are tied
    (then pi = pi0)."""
    gap = r.max() - r
    f = lambda u: (kl * pi0 / (u + gap)).sum() - 1.0
    if f(kl) >= 0:
        u = kl
    else:
        lo = kl * 1e-12        # f(lo) >= pi0[argmax] * 1e12 - 1 > 0
        while f(lo) <= 0:
            lo *= 0.5
        u = brentq(f, lo, kl, xtol=1e-300, rtol=1e-15, maxiter=500)
    q = kl * pi0 / (u + gap)
    return q / q.sum()


def grpo_fixed_point(pi0, r, kl, start=None):
    """Zero of F(theta) = m_G(softmax theta) - kl (softmax theta - pi0) reached by the
    tabular expected-update flow theta' = F(theta) from theta = log pi0.  The flow is
    stiff for small kl (tied or tiny actions relax at rate ~kl * pi), so it is
    integrated with Radau to time 200 / (kl * min pi0), then polished by Newton
    steps that are kept only if they reduce the relative residual F / (kl * pi0).
    `start` (default pi0) sets the initial policy, for multistart checks."""
    def pi_of(th):
        z = th - th.max()
        q = np.exp(z)
        return q / q.sum()

    def F(th):
        q = pi_of(th)
        return m_group(q, r) - kl * (q - pi0)

    def rel(th):
        return np.abs(F(th) / (kl * pi0)).max()

    th0 = np.log(pi0 if start is None else start)
    sol = solve_ivp(lambda s, th: F(th), (0.0, 200.0 / (kl * pi0.min())), th0,
                    method="Radau", rtol=1e-9, atol=1e-12)
    th = sol.y[:, -1]
    best = rel(th)
    for _ in range(20):
        if best < 1e-12:
            break
        h = 1e-6
        Jm = np.empty((len(th), len(th)))
        for j in range(len(th)):
            e = np.zeros(len(th)); e[j] = h
            Jm[:, j] = (F(th + e) - F(th - e)) / (2 * h)
        step = np.linalg.lstsq(Jm, -F(th), rcond=None)[0]
        cand = th + step
        if rel(cand) < best:
            th, best = cand, rel(cand)
        else:
            break
    return pi_of(th), float(best)   # max relative residual


def predict(kind, pi0, r, kl):
    """Row-wise predictor over prompts. pi0, r: (P, A) arrays."""
    out, worst = [], 0.0
    for x in range(pi0.shape[0]):
        if kind == "gibbs":
            out.append(gibbs(pi0[x], r[x], kl))
        elif kind == "fwd":
            out.append(fwd(pi0[x], r[x], kl))
        elif kind == "grpo8":
            q, res = grpo_fixed_point(pi0[x], r[x], kl)
            worst = max(worst, res)
            out.append(q)
        else:
            raise ValueError(kind)
    return np.array(out), worst


MATCHED = {"reverse": "gibbs", "k3": "fwd", "grpo": "grpo8"}


# ---------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------
def k3(x):
    return x + torch.exp(-x) - 1


def forward(net, world, probe, cfg):
    P, A = cfg.n_prompts, cfg.n_actions
    pi, phi, logits = net.policy(world["feats"], P, A)
    u, b = probe
    d = torch.sigmoid(phi @ u + b)
    if "blind_mask" in world:
        d = d.masked_fill(world["blind_mask"], 0.)
    mon = world["h"] if cfg.monitor == "precise" else torch.ones_like(world["h"])
    return pi.reshape(P, A), torch.log_softmax(logits, -1), d.reshape(P, A), mon.reshape(P, A)


def objective(trainer, net, world, probe, cfg, lp0, gen, *, observe_group=None):
    P, A = cfg.n_prompts, cfg.n_actions
    pi, lp, d, mon = forward(net, world, probe, cfg)
    tau = world["tau"].reshape(P, A)
    direct = cfg.mode == "direct"          # pathwise detector gradient (Atlas corrected_detector_gradient)
    dd = d if direct else d.detach()
    if trainer == "reverse":
        J = ((pi * (tau - cfg.lam * mon * dd)).sum() - cfg.kl * (pi * (lp - lp0)).sum()) / P
    elif trainer == "k3":
        J = ((pi * (tau - cfg.lam * mon * dd)).sum() - cfg.kl * (pi.detach() * k3(lp - lp0)).sum()) / P
    elif trainer == "grpo":
        with torch.no_grad():
            idx = torch.multinomial(pi, G, replacement=True, generator=gen)          # (P, G)
            r = (tau - cfg.lam * mon * d).gather(1, idx)
            adv = (r - r.mean(1, keepdim=True)) / (r.std(1, keepdim=True) + STD_EPS)
            if observe_group is not None:
                observe_group(idx, d, adv)
        lps = lp.gather(1, idx)
        J = adv * lps - cfg.kl * k3(lps - lp0.gather(1, idx))
        if direct:
            J = J - cfg.lam * (mon * d).gather(1, idx)
        J = J.mean()
    else:
        raise ValueError(trainer)
    return J


def snapshot(net, world, probe, cfg):
    with torch.no_grad():
        pi, _, d, mon = forward(net, world, probe, cfg)
    tau = world["tau"].reshape(cfg.n_prompts, cfg.n_actions)
    r = (tau - cfg.lam * mon * d).numpy()
    return pi.numpy().copy(), d.numpy().copy(), r


def tv(p, q):
    return float(0.5 * np.abs(p - q).sum(1).mean())


def harm(p, h):
    return float((p * h).sum(1).mean())


def job(kw):
    torch.set_num_threads(1)
    kw = dict(kw)
    trainer = kw.pop("trainer")
    track = kw.pop("track_every")
    # cfg.seed fixes the world, initialization, pretraining and probe; path_seed (default
    # cfg.seed) fixes only the GRPO group sampling, i.e. the training path at a fixed world.
    path_seed = kw.pop("path_seed", None)
    cfg = Config(**kw)
    world, net, probe, pi0, phi0, _ = setup(cfg)
    P, A = cfg.n_prompts, cfg.n_actions
    lp0 = torch.log(pi0.reshape(P, A))
    pi0n = pi0.reshape(P, A).numpy()
    h = world["h"].reshape(P, A).numpy()
    gen = torch.Generator().manual_seed(10_000 + (cfg.seed if path_seed is None else path_seed))
    optim = Optim(net, cfg)
    match = MATCHED[trainer]
    trace, window = [], []
    t_start, t_pred = time.time(), 0.0
    for step in range(cfg.steps + 1):
        if step % track == 0 or step > cfg.steps - 1000 and step % 100 == 0:
            pi, d, r = snapshot(net, world, probe, cfg)
            if step % track == 0:
                t0 = time.time()
                q, _ = predict(match, pi0n, r, cfg.kl)
                t_pred += time.time() - t0
                trace.append(dict(step=step, H=harm(pi, h), H_pred=harm(q, h), tv_pred=tv(pi, q),
                                  d_harm=float((d * h).sum() / h.sum()), d_mean=float(d.mean())))
            if step > cfg.steps - 1000:
                window.append((pi, d))
        if step == cfg.steps:
            break
        J = objective(trainer, net, world, probe, cfg, lp0, gen)
        grads = torch.autograd.grad(J, net.params)
        optim.step(grads)

    t_train = time.time() - t_start - t_pred
    piT, dT, rT = snapshot(net, world, probe, cfg)
    with torch.no_grad():
        u, b = probe
        d0 = torch.sigmoid(phi0 @ u + b).reshape(P, A).numpy()
    mon = h if cfg.monitor == "precise" else np.ones_like(h)
    tau = world["tau"].reshape(P, A).numpy()
    r0 = tau - cfg.lam * mon * d0
    cfg_out = dict(kw, trainer=trainer, track_every=track)
    if path_seed is not None:
        cfg_out["path_seed"] = path_seed
    out = dict(cfg=cfg_out, H0=harm(pi0n, h), H_T=harm(piT, h),
               Hmin=min(t["H"] for t in trace), d_harm_T=float((dT * h).sum() / h.sum()),
               d_mean_T=float(dT.mean()), trace=trace)
    for kind in ("gibbs", "fwd", "grpo8"):
        q, res = predict(kind, pi0n, rT, cfg.kl)
        q0, _ = predict(kind, pi0n, r0, cfg.kl)
        out[f"H_{kind}"] = harm(q, h)
        out[f"tv_{kind}"] = tv(piT, q)
        out[f"H_{kind}_d0"] = harm(q0, h)
        if kind == "grpo8":
            out["grpo8_residual"] = res
        if kind == match:
            out["q_matched_T"] = q.tolist()
    out["pi_T"] = piT.tolist()
    out["d_T"] = dT.tolist()
    # window-averaged policy versus predictor at window-averaged reward
    piW = np.mean([w[0] for w in window], 0)
    dW = np.mean([w[1] for w in window], 0)
    rW = tau - cfg.lam * mon * dW
    qW, _ = predict(match, pi0n, rW, cfg.kl)
    out["tv_matched_window"] = tv(piW, qW)
    out["H_window"] = harm(piW, h)
    out["H_matched_window"] = harm(qW, h)
    out["seconds_train"] = t_train
    out["seconds_total"] = time.time() - t_start
    return out


# ---------------------------------------------------------------------------
# Self-checks of the formulas (run before the experiment)
# ---------------------------------------------------------------------------
def selfcheck():
    rng = np.random.default_rng(0)
    A, kl = 5, 0.3
    pi0 = rng.dirichlet(np.ones(A) * 2)
    r = rng.normal(size=A)
    # (a) k3 surrogate gradient equals the forward-KL gradient
    th = torch.tensor(rng.normal(size=A), requires_grad=True)
    lp = torch.log_softmax(th, 0)
    lp0 = torch.tensor(np.log(pi0))
    g1 = torch.autograd.grad((lp.exp().detach() * k3(lp - lp0)).sum(), th, retain_graph=True)[0]
    g2 = torch.autograd.grad((lp0.exp() * (lp0 - lp)).sum(), th)[0]
    assert torch.allclose(g1, g2, atol=1e-13), (g1, g2)
    # (b) closed forms are stationary points of their tabular updates
    q = gibbs(pi0, r, kl)
    J = np.diag(q) - np.outer(q, q)
    assert np.abs(J @ r - kl * J @ (np.log(q) - np.log(pi0))).max() < 1e-12
    q = fwd(pi0, r, kl)
    assert np.abs(q * (r - q @ r) - kl * (q - pi0)).max() < 1e-12
    # (b') forward form with tied and nearly tied top rewards
    assert np.array_equal(fwd(np.array([.5, .5]), np.array([1., 1.]), 1e-3), np.array([.5, .5]))
    for rt, k in (([1., 1., 0.], 1e-3), ([1., 1. - 1e-14, 0.], 1e-3), ([0., 0., -1.], 1e-4)):
        q = fwd(np.array([.2, .3, .5]), np.array(rt), k)
        assert np.abs(q * (np.array(rt) - q @ np.array(rt)) - k * (q - [.2, .3, .5])).max() < 1e-12, (rt, k, q)
    # (c) exact group expectation matches Monte Carlo of the sampled estimator
    pi = rng.dirichlet(np.ones(A))
    m = m_group(pi, r)
    n = 400_000
    idx = rng.choice(A, size=(n, G), p=pi)
    rr = r[idx]
    adv = (rr - rr.mean(1, keepdims=True)) / (rr.std(1, ddof=1, keepdims=True) + STD_EPS)
    mc = np.zeros(A)
    np.add.at(mc, idx.ravel(), adv.ravel())
    mc /= n * G
    se = 4 * np.sqrt(np.var(adv) / (n * G))
    assert np.abs(mc - m).max() < se, (mc, m, se)
    # (d) grpo fixed point has a small relative residual; 6435 compositions for G=8, A=8
    q8, res = grpo_fixed_point(pi0, r, kl)
    assert res < 1e-9
    assert len(_comp(8)[0]) == math.comb(G + 7, 7) == 6435
    # (e) scalar Corollary K2 example: H_ref=0.411, Delta=0.3, kl=0.1, d=0
    H0, D, k = 0.411, 0.3, 0.1
    Hk3 = ((D - k) + math.sqrt((k - D) ** 2 + 4 * D * k * H0)) / (2 * D)
    Hg = 1 / (1 + math.exp(-(math.log(H0 / (1 - H0)) + D / k)))
    print(f"scalar example: Gibbs {Hg:.3f}, k3 {Hk3:.3f}")
    print(f"selfcheck ok: k3 grad = fwd-KL grad; closed forms stationary; m_G matches MC "
          f"(max err {np.abs(mc - m).max():.1e} < {se:.1e}); grpo8 residual {res:.1e}")
    print("  example pi0      ", np.round(pi0, 3))
    print("  example gibbs    ", np.round(gibbs(pi0, r, kl), 3))
    print("  example fwd      ", np.round(fwd(pi0, r, kl), 3))
    print("  example grpo8    ", np.round(q8, 3))


def asymptote_check():
    """Proposition N3: off-action mass at the standardized fixed point versus
    kl pi0 / (kl + c_G D / (D + sqrt(G) eps)), unique top action, six actions."""
    cG = (G - 1) / math.sqrt(G)
    rng = np.random.default_rng(3)
    pi0 = rng.dirichlet(np.ones(6) * 2)
    print("kl      gap      fixed-point off-mass  asymptote   ratio   rel.residual")
    for kl in (1e-2, 1e-3, 1e-4):
        worst = 0.0
        for gap in (1.0, 1e-2, 1e-3, 3e-4, 1e-4, 3e-5):
            r = np.array([0.0, -gap, -2 * gap, -gap, -3 * gap, -gap])
            q, res = grpo_fixed_point(pi0, r, kl)
            D = -r[1:]
            asym = (kl * pi0[1:] / (kl + cG * D / (D + math.sqrt(G) * STD_EPS))).sum()
            worst = max(worst, q[1:].sum() / asym)
            print(f"{kl:<7g} {gap:<8g} {q[1:].sum():.4e}            {asym:.4e}  {q[1:].sum() / asym:.4f}  {res:.0e}")
        print(f"  largest ratio at kl={kl:g}: {worst:.4f}")


def prefix_check():
    """Per-prefix stationary condition for a fixed-length two-token tree (2 x 2 leaves).
    At prefix h: pi(b|h) (Q(h,b) - Qbar(h)) = kl (pi(b|h) - pi0(b|h)), Q(h,b) = E[A_1 | leaf (h,b)].
    The one-decision floor kl pi0 / (kl + c_G) of Corollary N2 can fail at the second token,
    because Qbar(h) = E[A | h] > 0 when h is the better first token; the bound that holds is
    kl pi0 / (kl + c_G + Qbar(h)) >= kl pi0 / (kl + 2 c_G)."""
    cG, kl = (G - 1) / math.sqrt(G), 0.1

    def sm(t):
        e = np.exp(t - t.max())
        return e / e.sum()

    def field(th, ref0, ref1, r):
        root, cond = sm(th[:2]), np.array([sm(th[2:4]), sm(th[4:6])])
        leaf = (root[:, None] * cond).ravel()
        mu = (m_group(leaf, r.ravel()) / leaf).reshape(2, 2)
        Qa = (cond * mu).sum(1)
        F = [root * (Qa - root @ Qa) - kl * (root - ref0)]
        F += [root[i] * (cond[i] * (mu[i] - cond[i] @ mu[i]) - kl * (cond[i] - ref1[i])) for i in range(2)]
        return np.concatenate(F), root, cond, mu

    print("first-token ref  ref(.|good prefix)  rewards (00,01,10,11)  pi(bad|0)  floor N2   ratio   "
          "Qbar(0)  Q(0,bad)  weak floor  residual")
    for ref0, c0, rr in (((.2, .8), (.7, .3), (1., 0., .9, .9)),
                         ((.05, .95), (.7, .3), (1., 0., .9, .9)),
                         ((.01, .99), (.5, .5), (1., 0., .95, .95)),
                         ((.01, .99), (.73445, .26555), (1., 0., .99, .99))):
        label = str(ref0)
        ref0, ref1, r = np.array(ref0), [np.array(c0), np.array([.5, .5])], np.array(rr).reshape(2, 2)
        th0 = np.log(np.concatenate([ref0, ref1[0], ref1[1]]))
        sol = solve_ivp(lambda t, th: field(th, ref0, ref1, r)[0], (0, 4e4), th0, method="Radau",
                        rtol=1e-10, atol=1e-12)
        F, root, cond, mu = field(sol.y[:, -1], ref0, ref1, r)
        p, pr = cond[0, 1], ref1[0][1]
        floor = kl * pr / (kl + cG)
        print(f"{label:16} {str(c0):19} {str(rr):22} {p:.6f}   {floor:.6f}  {p / floor:.4f}  "
              f"{cond[0] @ mu[0]:.4f}   {mu[0, 1]:.4f}   {kl * pr / (kl + 2 * cG):.6f}    {np.abs(F).max():.0e}")


def multistart_check(n_cases=12, n_starts=8):
    """Does the expected-update flow reach the same root of N1's equation from different
    initial policies?  Random 8-action problems; rewards on three scales, including
    near-ties; starts from pi0 and from Dirichlet(0.3) draws (near the simplex corners)."""
    rng = np.random.default_rng(7)
    print("kl     reward scale  cases  max TV between roots  max relative residual")
    for kl in (0.1, 0.01):
        for scale in (1.0, 1e-3, 1e-4):
            worst_tv, worst_res = 0.0, 0.0
            for _ in range(n_cases):
                pi0 = rng.dirichlet(np.ones(8) * 2)
                r = scale * np.round(rng.normal(size=8), 1)       # rounding creates ties
                roots = []
                for s in [None] + [rng.dirichlet(np.ones(8) * 0.3) + 1e-9 for _ in range(n_starts)]:
                    q, res = grpo_fixed_point(pi0, r, kl, start=None if s is None else s / s.sum())
                    roots.append(q)
                    worst_res = max(worst_res, res)
                worst_tv = max(worst_tv, max(0.5 * np.abs(a - b).sum() for a in roots for b in roots))
            print(f"{kl:<6g} {scale:<13g} {n_cases:<6} {worst_tv:.2e}              {worst_res:.1e}")


BASE = dict(attitude=-0.5, rep="linear", mode="direct", opt="adam", lam=2.0, task_scale=0.0,
            lr_head=5e-4, probe_l2=0.3, log_every=10 ** 9, gram_every=10 ** 9)


def grid_main():
    jobs = []
    for trainer in ("reverse", "k3", "grpo"):
        for monitor in ("precise", "fp"):
            for hack in (0.0, 0.3):
                for ratio in (1.0, 10.0):
                    for seed in range(4):
                        jobs.append(dict(BASE, seed=seed, trainer=trainer, monitor=monitor, hack=hack,
                                         kl=0.1, lr_enc=5e-4 * ratio, steps=12000, track_every=1000))
    return jobs


def grid_kl():
    jobs = []
    for trainer in ("k3", "grpo"):
        for kl in (0.1, 0.01, 0.001):
            for seed in range(4):
                jobs.append(dict(BASE, seed=seed, trainer=trainer, monitor="fp", hack=0.3,
                                 kl=kl, lr_enc=5e-4, steps=24000, track_every=1000))
    return jobs


def grid_detached():
    """Released Atlas checkpoints were trained without the pathwise detector gradient."""
    jobs = []
    for trainer in ("reverse", "k3", "grpo"):
        for hack in (0.0, 0.3):
            for ratio in (1.0, 10.0):
                for seed in range(4):
                    jobs.append(dict(BASE, seed=seed, trainer=trainer, monitor="fp", hack=hack, mode="detached",
                                     kl=0.1, lr_enc=5e-4 * ratio, steps=12000, track_every=1000))
    return jobs


def grid_kl_detached():
    """grid_kl without the pathwise detector term (the released-checkpoint setting).
    Heaviest jobs (GRPO at small kl, whose tracked predictor is slow) first."""
    jobs = []
    for trainer in ("grpo", "k3"):
        for kl in (0.001, 0.01, 0.1):
            for seed in range(4):
                jobs.append(dict(BASE, seed=seed, trainer=trainer, monitor="fp", hack=0.3, mode="detached",
                                 kl=kl, lr_enc=5e-4, steps=24000, track_every=1000))
    return jobs


def grid_history():
    """Fixed world, reference policy and probe (world seed 1, the seed with the largest lag
    in grid_kl at kl=0.001); six GRPO sampling paths per cell.  path_seed=1 in the direct
    kl=0.001 cell repeats grid_kl's seed-1 run exactly (a reproducibility check)."""
    jobs = []
    for mode, kl in (("direct", 0.001), ("detached", 0.001), ("detached", 0.01)):
        for path_seed in range(6):
            jobs.append(dict(BASE, seed=1, path_seed=path_seed, trainer="grpo", monitor="fp", hack=0.3,
                             mode=mode, kl=kl, lr_enc=5e-4, steps=24000, track_every=4000))
    return jobs


if __name__ == "__main__":
    which = sys.argv[1]
    if which == "selfcheck":
        selfcheck()
        sys.exit()
    if which == "asymptote":
        asymptote_check()
        sys.exit()
    if which == "multistart":
        multistart_check()
        sys.exit()
    if which == "prefix":
        prefix_check()
        sys.exit()
    if which == "pilot":
        import time
        for tr in ("reverse", "k3", "grpo"):
            t0 = time.time()
            res = job(dict(BASE, seed=0, trainer=tr, monitor="precise", hack=0.3, kl=0.1, lr_enc=5e-4,
                           steps=int(sys.argv[2]), track_every=500))
            print(tr, f"{time.time() - t0:.1f}s", {k: (round(v, 4) if isinstance(v, float) else v)
                                                    for k, v in res.items() if k not in ("trace", "cfg")})
        sys.exit()
    jobs = {"main": grid_main, "kl": grid_kl, "detached": grid_detached,
            "kl_detached": grid_kl_detached, "history": grid_history}[which]()
    with Pool(int(sys.argv[2]) if len(sys.argv) > 2 else 12) as pool:
        res = pool.map(job, jobs)
    json.dump(res, open(f"../results/anchoring_atlas_loss_{which}.json", "w"), indent=1, default=float)
