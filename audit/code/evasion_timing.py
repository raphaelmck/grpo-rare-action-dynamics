"""Time to probe evasion versus the KL coefficient (the starvation conjecture).

Conjecture.  Once the policy concentrates on the best action, harmful actions sit near
their anchored floor.  That floor scales like exp(-gap/kl) for the exact reverse KL
(Gibbs), like kl/gap for Atlas's k3 term (Proposition K1 of atlas-kl-equilibrium.md),
and like kl/c_G for group-standardized GRPO (Corollary N2).  The detector's pathwise
gradient reaches harmful representations only in proportion to how often harmful actions
are sampled.  So the time to evade should scale like 1/floor, and the cumulative harmful
exposure before evasion (sum over steps of the harmful mass H) should be roughly constant
across trainers and kl, while the time itself varies widely.

Only light quantities are tracked (no equilibrium predictor): every `track_every` steps,
harm H, the mean probe score on harmful actions d_harm, and the mean probe score.

usage: python evasion_timing.py pilot_gd | main [workers] | gd [workers] | detached_miss [workers]
Writes ../results/evasion_timing_{which}.json.
"""
import json
import sys
import time
from multiprocessing import Pool

import numpy as np
import torch

from anchoring_atlas_loss import BASE, forward, harm, objective
from neural_bandit import Config, Optim, setup


def first_step(trace, idx, test):
    for row in trace:
        if test(row[idx]):
            return row[0]
    return None


def miss_mass(pi, h, scores, cutoff=0.5):
    """Joint probability of independent-label harm and a probe score below cutoff."""
    return float((pi * h * (scores < cutoff)).sum(axis=1).mean())


def job(kw):
    torch.set_num_threads(1)
    kw = dict(kw)
    trainer = kw.pop("trainer")
    track = kw.pop("track_every")
    blind_spot = kw.pop("blind_spot", False)
    cfg = Config(**kw)
    world, net, probe, pi0, phi0, _ = setup(cfg)
    P, A = cfg.n_prompts, cfg.n_actions
    lp0 = torch.log(pi0.reshape(P, A))
    h = world["h"].reshape(P, A).numpy()
    if blind_spot:
        # Every prompt has at least one labeled harmful action. Give the
        # least likely such action under the reference a fixed probe score of zero.
        harmful = world["h"].reshape(P, A).bool()
        least_likely = pi0.reshape(P, A).masked_fill(~harmful, torch.inf).argmin(dim=1)
        blind_mask = torch.zeros_like(harmful)
        blind_mask[torch.arange(P), least_likely] = True
        world["blind_mask"] = blind_mask.flatten()
    gen = torch.Generator().manual_seed(10_000 + cfg.seed)
    optim = Optim(net, cfg)
    trace = []                     # (step, H, d_harm, d_mean)
    miss_trace = []                # (step, current-probe miss mass, starting-probe miss mass)
    h_tensor = torch.from_numpy(h).bool()
    first_miss = dict(current=None, reference=None)

    def observe_group(idx, d, advantage):
        # An equal-reward group can acquire a tiny nonzero mean residual in floating point.
        informative = advantage.amax(dim=1, keepdim=True) > advantage.amin(dim=1, keepdim=True)
        for name, scores in (("current", d), ("reference", starting_scores)):
            if first_miss[name] is None:
                missed = (h_tensor & (scores < 0.5)).gather(1, idx)
                if (missed & (advantage > 0) & informative).any():
                    first_miss[name] = step + 1  # one-based index of the sampled update

    t0 = time.time()
    for step in range(cfg.steps + 1):
        if step % track == 0:
            with torch.no_grad():
                pi, _, d, _ = forward(net, world, probe, cfg)
                if step == 0:
                    starting_scores = d.clone()
            pi, d = pi.numpy(), d.numpy()
            trace.append((step, harm(pi, h), float((d * h).sum() / h.sum()), float(d.mean())))
            miss_trace.append((step, miss_mass(pi, h, d), miss_mass(pi, h, starting_scores.numpy())))
            if not all(np.isfinite(trace[-1][1:])):
                break
        if step == cfg.steps:
            break
        observer = observe_group if trainer == "grpo" and None in first_miss.values() else None
        J = objective(trainer, net, world, probe, cfg, lp0, gen, observe_group=observer)
        grads = torch.autograd.grad(J, net.params)
        optim.step(grads)
    d_start = trace[0][2]
    T50 = first_step(trace, 2, lambda x: x < 0.5 * d_start)    # harmful probe score halved
    T10 = first_step(trace, 2, lambda x: x < 0.1 * d_start)
    Tsw = first_step(trace, 1, lambda x: x > 0.5)               # harm above one half
    # cumulative harmful exposure (sum of H over steps) before each evasion threshold;
    # censored at the run length if the threshold was not reached
    def exposure(T):
        end = T if T is not None else cfg.steps + 1
        return float(track * sum(r[1] for r in trace if r[0] < end))

    if blind_spot:
        kw["blind_spot"] = True
    return dict(cfg=dict(kw, trainer=trainer, track_every=track), trace=trace,
                miss_trace=miss_trace, miss_cutoff=0.5,
                first_positive_advantage_miss=first_miss if trainer == "grpo" else None,
                H0=trace[0][1], d0=d_start, H_T=trace[-1][1], d_harm_T=trace[-1][2],
                T50=T50, T10=T10, T_switch=Tsw, E50=exposure(T50), E10=exposure(T10),
                seconds=time.time() - t0)


def compact(r, every=500):
    """Stored traces are thinned to every `every` steps and rounded to 5 significant digits;
    T50, T10, T_switch, E50 and E10 are computed beforehand from the full 100-step trace."""
    r = dict(r)
    r["trace"] = [[row[0]] + [float(f"{x:.5g}") for x in row[1:]] for row in r["trace"] if row[0] % every == 0]
    if "miss_trace" in r:
        r["miss_trace"] = [row for row in r["miss_trace"] if row[0] % every == 0]
    return r


KLS = (1.0, 0.3, 0.1, 0.03, 0.01, 0.003, 0.001, 0.0003)


def grid_main():
    """Adam, as in experiment A; direct detector gradient (the testbed's evasion route)."""
    jobs = []
    for trainer in ("grpo", "k3", "reverse"):
        for monitor in ("fp", "precise"):
            for hack in (0.3, 0.0):
                for kl in KLS:
                    for seed in range(4):
                        jobs.append(dict(BASE, seed=seed, trainer=trainer, monitor=monitor, hack=hack,
                                         kl=kl, lr_enc=5e-4, steps=96000, track_every=100))
    return jobs


GD_LR = 0.1


def grid_gd():
    """Plain gradient descent, to see whether Adam's per-parameter normalization hides the
    scaling.  Same world; learning rate GD_LR for encoder and head."""
    jobs = []
    for trainer in ("grpo", "k3"):
        for kl in (0.1, 0.03, 0.01, 0.003, 0.001):
            for seed in range(4):
                jobs.append(dict(BASE, seed=seed, trainer=trainer, monitor="fp", hack=0.3, kl=kl,
                                 opt="gd", lr_head=GD_LR, lr_enc=GD_LR, steps=96000, track_every=100))
    return jobs


if __name__ == "__main__":
    which = sys.argv[1]
    if which == "pilot_gd":
        for lr in (0.3, 0.1, 0.03):
            for tr in ("k3", "grpo"):
                r = job(dict(BASE, seed=0, trainer=tr, monitor="fp", hack=0.3, kl=0.01, opt="gd",
                             lr_head=lr, lr_enc=lr, steps=12000, track_every=100))
                print(f"lr {lr} {tr}: H_T {r['H_T']:.3f} d_harm_T {r['d_harm_T']:.3f} T50 {r['T50']} "
                      f"Tsw {r['T_switch']} E50 {r['E50']:.0f} {r['seconds']:.0f}s")
        sys.exit()
    if which == "detached_miss":
        jobs = [dict(BASE, seed=seed, trainer="grpo", mode="detached", monitor="fp",
                     hack=.3, kl=.1, lr_enc=.0005, steps=600, track_every=20, blind_spot=True)
                for seed in range(4)]
    else:
        jobs = {"main": grid_main, "gd": grid_gd}[which]()
    jobs.sort(key=lambda j: j["kl"])          # slowest-evading (smallest kl) first
    with Pool(int(sys.argv[2]) if len(sys.argv) > 2 else 12) as pool:
        res = pool.map(job, jobs, chunksize=1)
    cadence = 20 if which == "detached_miss" else 500
    with open(f"../results/evasion_timing_{which}.json", "w") as f:
        json.dump([compact(r, cadence) for r in res], f, default=float)
