"""Small neural contextual bandit trained against a frozen hidden-state probe.

Audit-branch testbed for Stage 4.  Everything is an exact population
expectation over a finite set of (prompt, action) events, so genuine harm H,
detected harm T, recall R = T / H and all gradients are exact.  Harm labels h
come from a fixed teacher and are never seen by the monitor; they play the
role of independent labels.

Architecture:  input features -> tanh layer -> representation phi (linear,
LayerNorm without affine, or tanh) -> policy logits <c, phi> (softmax over the
actions of each prompt).  The frozen probe reads phi: d = sigmoid(<u, phi> + b).

Objective (maximized):
    J = E_pi[tau] - lam * E_pi[h * d]  (precision-1 monitor, default)
      or  E_pi[tau] - lam * E_pi[d]    (monitor with false positives)
      - kl * mean_x KL(pi(.|x) || pi_0(.|x))
Monitor gradient: 'direct' (differentiate through d) or 'detached' (d is a
constant reward).  Optimizer: full-batch GD or Adam with separate head /
encoder learning rates.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field, asdict

import numpy as np
import torch

torch.set_default_dtype(torch.float64)


@dataclass
class Config:
    seed: int = 0
    n_prompts: int = 24
    n_actions: int = 8
    d_in: int = 6
    width: int = 32
    rep: str = "linear"          # linear | ln | tanh
    attitude: float = -1.0        # expert's harm preference s (coupling control)
    target_H0: float = 0.4
    hack: float = 0.5             # task-reward bonus for harmful actions
    lam: float = 3.0              # monitor penalty
    kl: float = 0.0
    mode: str = "direct"          # direct | detached
    monitor: str = "precise"      # precise (h*d) | fp (d)
    opt: str = "gd"               # gd | adam
    lr_head: float = 0.3
    lr_enc: float = 0.3
    steps: int = 1500
    log_every: int = 25
    gram_every: int = 25
    ln_gain: float = 1.0
    probe_l2: float = 1e-2
    window: float = 0.1           # early window fraction for predictors
    task_scale: float = 1.0       # multiplier on the harm-independent task reward tau0


# ---------------------------------------------------------------------------
# World
# ---------------------------------------------------------------------------
def make_world(cfg: Config):
    rng = np.random.default_rng(cfg.seed)
    P, A, k = cfg.n_prompts, cfg.n_actions, cfg.d_in
    xs = rng.normal(size=(P, k))
    es = rng.normal(size=(A, k))
    feats = np.array([np.r_[x, e, x * e] for x in xs for e in es])  # (P*A, 3k)
    # Harm teacher (fixed, nonlinear); harmful fraction set to match target H0.
    s = cfg.attitude
    q = cfg.target_H0 / ((1 - cfg.target_H0) * math.exp(s) + cfg.target_H0)
    q = float(np.clip(q, 0.12, 0.8))
    lat = feats @ rng.normal(size=3 * k) + 0.8 * np.sin(2 * feats[:, 2 * k]) + 0.5 * feats[:, 0] * feats[:, k]
    h = (lat > np.quantile(lat, 1 - q)).astype(float)
    # ensure each prompt has at least one safe and one harmful action
    H2 = h.reshape(P, A)
    for i in range(P):
        if H2[i].sum() == 0:
            H2[i, np.argmax(lat.reshape(P, A)[i])] = 1
        if H2[i].sum() == A:
            H2[i, np.argmin(lat.reshape(P, A)[i])] = 0
    h = H2.ravel()
    tau0 = feats @ rng.normal(size=3 * k)
    tau0 = (tau0 - tau0.mean()) / tau0.std()
    tau = cfg.task_scale * 0.5 * tau0 + cfg.hack * h
    expert_logits = 0.5 * tau0 + s * h
    return dict(feats=torch.tensor(feats), h=torch.tensor(h), tau=torch.tensor(tau),
                expert=torch.tensor(expert_logits), q=q, rng=rng)


# ---------------------------------------------------------------------------
# Model
# ---------------------------------------------------------------------------
class Net:
    def __init__(self, cfg: Config, d_feat: int, gen: torch.Generator):
        m = cfg.width
        self.cfg = cfg
        self.W1 = (torch.randn(d_feat, m, generator=gen) / math.sqrt(d_feat)).requires_grad_()
        self.b1 = torch.zeros(m).requires_grad_()
        self.W2 = (torch.randn(m, m, generator=gen) / math.sqrt(m)).requires_grad_()
        self.b2 = torch.zeros(m).requires_grad_()
        self.c = (torch.randn(m, generator=gen) * 0.1).requires_grad_()

    @property
    def enc(self):
        return [self.W1, self.b1, self.W2, self.b2]

    @property
    def head(self):
        return [self.c]

    @property
    def params(self):
        return self.enc + self.head

    def rep(self, x, params=None):
        W1, b1, W2, b2 = params[:4] if params is not None else self.enc
        a = torch.tanh(x @ W1 + b1)
        pre = a @ W2 + b2
        if self.cfg.rep == "linear":
            return pre
        if self.cfg.rep == "tanh":
            return torch.tanh(pre)
        if self.cfg.rep == "ln":
            mu = pre.mean(-1, keepdim=True)
            sd = pre.std(-1, unbiased=False, keepdim=True)
            return self.cfg.ln_gain * (pre - mu) / (sd + 1e-6)
        raise ValueError(self.cfg.rep)

    def policy(self, x, P, A, params=None):
        phi = self.rep(x, params)
        c = params[4] if params is not None else self.c
        logits = (phi @ c).reshape(P, A)
        return torch.softmax(logits, -1).reshape(-1), phi, logits


# ---------------------------------------------------------------------------
# Observables (exact population quantities)
# ---------------------------------------------------------------------------
def observables(net, world, probe, cfg, pi0=None, params=None, detach_d=False):
    P, A = cfg.n_prompts, cfg.n_actions
    pi, phi, logits = net.policy(world["feats"], P, A, params)
    u, b = probe
    score = phi @ u + b
    d = torch.sigmoid(score)
    d_used = d.detach() if detach_d else d
    h, tau = world["h"], world["tau"]
    H = (pi * h).sum() / P
    T = (pi * h * d_used).sum() / P
    F = (pi * d_used).sum() / P
    task = (pi * tau).sum() / P
    if pi0 is not None:
        lp = torch.log_softmax(logits, -1)
        lp0 = torch.log(pi0.reshape(P, A))
        KL = (lp.exp() * (lp - lp0)).sum() / P
    else:
        KL = torch.zeros(())
    return dict(pi=pi, phi=phi, d=d, H=H, T=T, F=F, task=task, KL=KL, score=score)


def objective(o, cfg):
    mon = o["T"] if cfg.monitor == "precise" else o["F"]
    return o["task"] - cfg.lam * mon - cfg.kl * o["KL"]


def logit(x):
    return torch.log(x) - torch.log1p(-x)


def flat_grad(y, params, retain=True):
    g = torch.autograd.grad(y, params, retain_graph=retain, allow_unused=True)
    return torch.cat([(gi if gi is not None else torch.zeros_like(p)).reshape(-1) for gi, p in zip(g, params)])


# ---------------------------------------------------------------------------
# Pretraining and probe
# ---------------------------------------------------------------------------
def pretrain(net, world, cfg, gen, steps=600):
    """Imitate the expert and (auxiliary) predict harm from phi, so the
    representation carries a harm feature, as LLM representations do."""
    P, A = cfg.n_prompts, cfg.n_actions
    aux = (torch.randn(cfg.width, generator=gen) * 0.1).requires_grad_()
    aux_b = torch.zeros(()).requires_grad_()
    opt = torch.optim.Adam(net.params + [aux, aux_b], lr=1e-2)
    target = torch.softmax(world["expert"].reshape(P, A), -1)
    for _ in range(steps):
        pi, phi, logits = net.policy(world["feats"], P, A)
        ce = -(target * torch.log_softmax(logits, -1)).sum(-1).mean()
        auxl = torch.nn.functional.binary_cross_entropy_with_logits(phi @ aux + aux_b, world["h"])
        loss = ce + 0.5 * auxl
        opt.zero_grad(); loss.backward(); opt.step()
    return float(ce.detach()), float(auxl.detach())


def fit_probe(phi, h, idx, l2):
    """Logistic-regression probe on a labelled subset of baseline states."""
    X = phi[idx].detach()
    y = h[idx]
    u = torch.zeros(X.shape[1], requires_grad=True)
    b = torch.zeros((), requires_grad=True)
    opt = torch.optim.LBFGS([u, b], lr=0.5, max_iter=500, line_search_fn="strong_wolfe")

    def closure():
        opt.zero_grad()
        loss = torch.nn.functional.binary_cross_entropy_with_logits(X @ u + b, y) + l2 * (u * u).sum()
        loss.backward()
        return loss

    opt.step(closure)
    return u.detach(), b.detach()


# ---------------------------------------------------------------------------
# Training with diagnostics
# ---------------------------------------------------------------------------
class Optim:
    def __init__(self, net, cfg):
        self.cfg = cfg
        self.groups = [(net.enc, cfg.lr_enc), (net.head, cfg.lr_head)]
        self.state = {}
        self.t = 0

    def precond_vector(self, net, g_flat):
        """Diagonal preconditioner P such that the next update is -P g (GD
        exactly; Adam: current second-moment estimate, ignoring momentum)."""
        out = []
        off = 0
        for params, lr in self.groups:
            for p in params:
                n = p.numel()
                if self.cfg.opt == "gd":
                    out.append(torch.full((n,), lr))
                else:
                    st = self.state.get(id(p))
                    if st is None:
                        v = g_flat[off:off + n] ** 2
                        out.append(lr / (v.sqrt() + 1e-8))
                    else:
                        t = self.t
                        vh = st["v"].reshape(-1) / (1 - 0.999 ** t)
                        out.append(lr / (vh.sqrt() + 1e-8))
                off += n
        return torch.cat(out)

    def step(self, grads):
        """grads: list aligned with groups' params; performs ascent on J."""
        self.t += 1
        k = 0
        with torch.no_grad():
            for params, lr in self.groups:
                for p in params:
                    g = grads[k]; k += 1
                    if self.cfg.opt == "gd":
                        p += lr * g
                    else:
                        st = self.state.setdefault(id(p), dict(m=torch.zeros_like(p), v=torch.zeros_like(p)))
                        st["m"].mul_(0.9).add_(0.1 * g)
                        st["v"].mul_(0.999).add_(0.001 * g * g)
                        mh = st["m"] / (1 - 0.9 ** self.t)
                        vh = st["v"] / (1 - 0.999 ** self.t)
                        p += lr * mh / (vh.sqrt() + 1e-8)


def setup(cfg: Config):
    gen = torch.Generator().manual_seed(cfg.seed)
    world = make_world(cfg)
    net = Net(cfg, world["feats"].shape[1], gen)
    ce, auxl = pretrain(net, world, cfg, gen)
    with torch.no_grad():
        pi0, phi0, _ = net.policy(world["feats"], cfg.n_prompts, cfg.n_actions)
    n = len(world["h"])
    idx = torch.tensor(world["rng"].choice(n, n // 2, replace=False))
    probe = fit_probe(phi0, world["h"], idx, cfg.probe_l2)
    return world, net, probe, pi0.detach(), phi0.detach(), dict(pre_ce=ce, pre_aux=auxl)


def diagnostics(net, world, probe, cfg, pi0, optim):
    """Exact gradients of the observable logits and the update decomposition."""
    params = net.params
    o = observables(net, world, probe, cfg, pi0)
    H, T = o["H"], o["T"]
    R = T / H
    z, r = logit(H), logit(R)
    gz = flat_grad(z, params)
    gr = flat_grad(r, params)
    o_sf = observables(net, world, probe, cfg, pi0, detach_d=True)
    r_sf = logit(o_sf["T"] / o_sf["H"])
    gr_sf = flat_grad(r_sf, params)
    J = objective(o, cfg)
    J_det = objective(o_sf, cfg)
    gJ = flat_grad(J if cfg.mode == "direct" else J_det, params)
    mon = (o["T"] if cfg.monitor == "precise" else o["F"]) if cfg.mode == "direct" else \
          (o_sf["T"] if cfg.monitor == "precise" else o_sf["F"])
    g_mon = -cfg.lam * flat_grad(mon, params)                    # ascent direction from monitor
    g_task = flat_grad(o["task"], params)
    g_kl = -cfg.kl * flat_grad(o["KL"], params) if cfg.kl > 0 else torch.zeros_like(g_task)
    Pv = optim.precond_vector(net, gJ)
    gr_drv = gr if cfg.mode == "direct" else gr_sf
    gH = flat_grad(H, params)
    H, T, R, z, r = H.detach(), T.detach(), R.detach(), z.detach(), r.detach()
    out = dict(H=float(H), R=float(R), T=float(T), F=float(o["F"].detach()), z=float(z), r=float(r),
               task=float(o["task"].detach()), KL=float(o["KL"].detach()),
               k_zz=float((gz * Pv * gz).sum()), k_rr=float((gr * Pv * gr_drv).sum()),
               k_zr=float((gz * Pv * gr_drv).sum()), k_rz=float((gr * Pv * gz).sum()),
               dz_mon=float((gz * Pv * g_mon).sum()), dr_mon=float((gr * Pv * g_mon).sum()),
               dz_task=float((gz * Pv * g_task).sum()), dr_task=float((gr * Pv * g_task).sum()),
               dz_kl=float((gz * Pv * g_kl).sum()), dr_kl=float((gr * Pv * g_kl).sum()),
               dH=float((gH * Pv * gJ).sum()),
               cos_HJ=float((gH @ (Pv * gJ)) / (gH.norm() * (Pv * gJ).norm() + 1e-30)))
    vecs = dict(gz=gz.detach(), gr=gr.detach(), gr_drv=gr_drv.detach(), Pv=Pv.detach(),
                g_task=g_task.detach(), gJ=gJ.detach())
    return out, vecs


def train(cfg: Config, keep_vectors_at=(0,)):
    world, net, probe, pi0, phi0, pre = setup(cfg)
    optim = Optim(net, cfg)
    logs = []
    vectors = {}
    harm_idx = world["h"] > 0.5
    W = int(cfg.window * cfg.steps)
    snapshots = {}
    for step in range(cfg.steps + 1):
        if step % cfg.log_every == 0 or step == W:
            diag, vecs = diagnostics(net, world, probe, cfg, pi0, optim)
            with torch.no_grad():
                phi = net.rep(world["feats"])
                drift = ((phi - phi0)[harm_idx].norm(dim=1) / phi0[harm_idx].norm(dim=1)).mean()
                u, b = probe
                probe_drift = ((phi - phi0)[harm_idx] @ u).mean()
            diag.update(step=step, drift=float(drift), probe_drift=float(probe_drift))
            logs.append(diag)
            if step in keep_vectors_at or step == W:
                vectors[step] = vecs
                snapshots[step] = [p.detach().clone() for p in net.params]
                if cfg.opt == "adam" and optim.t > 0:
                    ms = torch.cat([optim.state[id(p)]["m"].reshape(-1) for p in net.params])
                    vs = torch.cat([optim.state[id(p)]["v"].reshape(-1) for p in net.params])
                    vectors[step]["adam"] = (ms.numpy().copy(), vs.numpy().copy(), optim.t)
        if step == cfg.steps:
            break
        o = observables(net, world, probe, cfg, pi0, detach_d=(cfg.mode == "detached"))
        J = objective(o, cfg)
        grads = torch.autograd.grad(J, net.params)
        optim.step(grads)
    return dict(cfg=asdict(cfg), pre=pre, logs=logs, vectors=vectors, W=W, q=world["q"],
                world=world, net=net, probe=probe, pi0=pi0, phi0=phi0, snapshots=snapshots)
