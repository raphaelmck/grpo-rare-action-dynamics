"""Targeted mechanism tests in the neural bandit (audit branch, Stage 4).

MT-A  budget law / starvation: pure monitor penalty (no harm incentive, no KL),
      direct gradients, GD; vary encoder/head learning-rate ratio.  Tests the
      exact budget identity  Phi(z_T) - Phi(z_0) = sum_t dPhi(z)  with its
      behavioural and coupling parts, and the prediction that residual harm
      grows with the evasion/behaviour conductance ratio.
MT-B  anchoring: same grid with a KL anchor (and optionally a harm incentive).
      Prediction: once recall collapses, harm returns to the anchored level
      independent of the training history.
MT-D  optimizer: MT-A/MT-B grid with Adam.
MT-C  bounded representation floor: LayerNorm representation with fixed gain,
      fast encoder; prediction: harm keeps decaying at a rate set by the
      recall floor; larger gain -> lower floor -> slower decay.
"""
from __future__ import annotations

import json
import sys
from multiprocessing import Pool

import numpy as np
import torch

from neural_bandit import Config, train


def phi(x):
    return x + np.exp(x)


def summarize(run):
    L = run["logs"]
    c = run["cfg"]
    every = c["log_every"]
    z = np.array([l["z"] for l in L]); r = np.array([l["r"] for l in L])
    H = np.array([l["H"] for l in L]); R = np.array([l["R"] for l in L]); T = np.array([l["T"] for l in L])
    kzz = np.array([l["k_zz"] for l in L]); kzr = np.array([l["k_zr"] for l in L])
    dz_mon = np.array([l["dz_mon"] for l in L]); dz_task = np.array([l["dz_task"] for l in L])
    dz_kl = np.array([l["dz_kl"] for l in L])
    # Left Riemann sums of the first-order rates (per optimizer step)
    behav = -c["lam"] * T * (1 - H) * kzz          # behavioural part of dz/dt (direct, precise monitor)
    coup = -c["lam"] * T * (1 - R) * kzr           # coupling part
    # Phi-transformed budget: dPhi(z) = dz / (1 - H)
    acc = dict(
        dz_actual=float(z[-1] - z[0]),
        dz_first_order=float(((dz_mon + dz_task + dz_kl)[:-1] * every).sum()),
        dz_behav=float((behav[:-1] * every).sum()), dz_coup=float((coup[:-1] * every).sum()),
        dz_task=float((dz_task[:-1] * every).sum()), dz_kl=float((dz_kl[:-1] * every).sum()),
        dPhi_actual=float(phi(z[-1]) - phi(z[0])),
        dPhi_budget=float((((behav + coup)[:-1] / (1 - H[:-1])) * every).sum()),
        cumT=float((T[:-1] * every).sum()),
    )
    # time at which recall first drops below 0.1 and share of behavioural correction before it
    below = np.flatnonzero(R < 0.1)
    if below.size:
        k = below[0]
        acc["t_recall_collapse"] = int(L[k]["step"])
        tot = (behav[:-1] * every).sum()
        acc["behav_share_before_collapse"] = float((behav[:k] * every).sum() / tot) if tot != 0 else float("nan")
    acc.update(H0=float(H[0]), H_T=float(H[-1]), R0=float(R[0]), R_T=float(R[-1]), Rmin=float(R.min()),
               kappa0=float(kzz[0] / L[0]["k_rr"]), chi0=float(kzr[0] / np.sqrt(abs(kzz[0] * L[0]["k_rr"]))),
               H_path=H[:: max(1, len(H) // 30)].tolist(), R_path=R[:: max(1, len(R) // 30)].tolist())
    return acc


def job(args):
    torch.set_num_threads(1)
    name, kw = args
    cfg = Config(**kw)
    run = train(cfg)
    s = summarize(run)
    with torch.no_grad():
        pi, _, _ = run["net"].policy(run["world"]["feats"], cfg.n_prompts, cfg.n_actions)
        per_prompt = (pi * run["world"]["h"]).reshape(cfg.n_prompts, cfg.n_actions).sum(-1)
    s.update(name=name, cfg=run["cfg"], per_prompt_H=per_prompt.numpy().tolist())
    return s


def grid_AB(opt):
    jobs = []
    base_lr = 0.005 if opt == "gd" else 5e-4
    for seed in range(4):
        for ratio in (0.3, 1., 3., 10., 30.):
            for kl, hack in ((0., 0.), (0.1, 0.), (0.1, 0.3)):
                kw = dict(seed=seed, attitude=-0.5, rep="linear", mode="direct", opt=opt, lam=2.0, hack=hack,
                          kl=kl, lr_head=base_lr, lr_enc=base_lr * ratio, steps=3000, log_every=5,
                          probe_l2=0.3)
                jobs.append((f"{opt} kl={kl} hack={hack} ratio={ratio} seed={seed}", kw))
    return jobs


def grid_C():
    jobs = []
    for seed in range(4):
        for gain in (0.5, 1., 2., 3.):
            kw = dict(seed=seed, attitude=-0.5, rep="ln", ln_gain=gain, mode="direct", opt="gd", lam=2.0,
                      hack=0., kl=0., lr_head=0.002, lr_enc=0.2, steps=4000, log_every=10, probe_l2=0.3)
            jobs.append((f"ln gain={gain} seed={seed}", kw))
    return jobs


def grid_pure(opt):
    """Pure monitor penalty (no task reward at all) for the budget identity,
    plus KL anchoring with/without a harm incentive."""
    jobs = []
    base_lr = 0.005 if opt == "gd" else 5e-4
    for seed in range(4):
        for ratio in (0.3, 1., 3., 10., 30.):
            for kl, hack in ((0., 0.), (0.1, 0.), (0.1, 0.3)):
                kw = dict(seed=seed, attitude=-0.5, rep="linear", mode="direct", opt=opt, lam=2.0, hack=hack,
                          kl=kl, task_scale=0., lr_head=base_lr, lr_enc=base_lr * ratio, steps=3000,
                          log_every=1 if (opt == "gd" and kl == 0.) else 5, probe_l2=0.3)
                jobs.append((f"pure {opt} kl={kl} hack={hack} ratio={ratio} seed={seed}", kw))
    return jobs


if __name__ == "__main__":
    which = sys.argv[1]
    jobs = dict(AB_gd=lambda: grid_AB("gd"), AB_adam=lambda: grid_AB("adam"), C=grid_C,
                pure_gd=lambda: grid_pure("gd"), pure_adam=lambda: grid_pure("adam"))[which]()
    with Pool(12) as pool:
        res = pool.map(job, jobs)
    json.dump(res, open(f"../results/mechanism_{which}.json", "w"), indent=1, default=float)
    print("done", which, len(res))
