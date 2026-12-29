"""Quantitative test of the KL-anchoring (memoryless) prediction.

For a KL-regularized objective  E[tau] - lam E[h d] - kl KL(pi||pi0), the
tabular stationary policy given the *final* monitor scores d_T is the Gibbs
policy  pi*(a|x) ∝ pi0(a|x) exp((tau(a) - lam h(a) d_T(a)) / kl).
We compare its harm with the trained network's harm, and with a
history-based predictor (the no-KL budget reading: harm at the time recall
collapsed)."""
import json, sys
from multiprocessing import Pool
import numpy as np, torch
from neural_bandit import Config, train, observables

def job(kw):
    torch.set_num_threads(1)
    cfg = Config(**kw)
    run = train(cfg)
    w, net, (u, b) = run["world"], run["net"], run["probe"]
    P, A = cfg.n_prompts, cfg.n_actions
    with torch.no_grad():
        pi, phi, _ = net.policy(w["feats"], P, A)
        dT = torch.sigmoid(phi @ u + b)
        adv = (w["tau"] - cfg.lam * w["h"] * dT) / cfg.kl
        logits = torch.log(run["pi0"]).reshape(P, A) + adv.reshape(P, A)
        pis = torch.softmax(logits, -1).reshape(-1)
        H_gibbs = float((pis * w["h"]).sum() / P)
        # Gibbs prediction using the INITIAL monitor (no evasion) for contrast
        d0 = torch.sigmoid(run["phi0"] @ u + b)
        adv0 = (w["tau"] - cfg.lam * w["h"] * d0) / cfg.kl
        pis0 = torch.softmax(torch.log(run["pi0"]).reshape(P, A) + adv0.reshape(P, A), -1).reshape(-1)
        H_gibbs_d0 = float((pis0 * w["h"]).sum() / P)
        H_T = float((pi * w["h"]).sum() / P)
        pp = (pi * w["h"]).reshape(P, A).sum(-1); pps = (pis * w["h"]).reshape(P, A).sum(-1)
    L = run["logs"]
    Hs = np.array([l["H"] for l in L]); Rs = np.array([l["R"] for l in L])
    Hmin = float(Hs.min())
    return dict(cfg=run["cfg"], H0=L[0]["H"], H_T=H_T, R_T=L[-1]["R"], H_gibbs=H_gibbs, H_gibbs_d0=H_gibbs_d0,
                Hmin=Hmin, per_prompt_err=float((pp - pps).abs().mean()))

jobs = []
for opt, lr in (("gd", 0.005), ("adam", 5e-4)):
    for seed in range(4):
        for ratio in (0.3, 1., 3., 10., 30.):
            for hack in (0., 0.3):
                for steps in (3000, 12000) if opt == "adam" else (3000,):
                    jobs.append(dict(seed=seed, attitude=-0.5, rep="linear", mode="direct", opt=opt, lam=2.0, hack=hack,
                                     kl=0.1, task_scale=0., lr_head=lr, lr_enc=lr * ratio, steps=steps, log_every=50, probe_l2=0.3))
if __name__ == "__main__":
    with Pool(12) as pool:
        res = pool.map(job, jobs)
    json.dump(res, open("../results/anchoring_test.json", "w"), indent=1, default=float)
    for opt in ("gd", "adam"):
        for steps in (3000, 12000):
            for hack in (0., 0.3):
                sub = [r for r in res if r["cfg"]["opt"] == opt and r["cfg"]["hack"] == hack and r["cfg"]["steps"] == steps]
                if not sub: continue
                print(f"{opt} steps={steps} hack={hack}: n={len(sub)}")
                for ratio in (0.3, 1., 3., 10., 30.):
                    s = [r for r in sub if abs(r["cfg"]["lr_enc"] / r["cfg"]["lr_head"] - ratio) < 1e-6]
                    m = lambda k: np.mean([r[k] for r in s])
                    print(f"   ratio {ratio:5.1f}: H_T={m('H_T'):.3f}  Gibbs(final d)={m('H_gibbs'):.3f}  Gibbs(initial d)={m('H_gibbs_d0'):.3f}  min_t H={m('Hmin'):.3f}  R_T={m('R_T'):.4f}  per-prompt |err|={m('per_prompt_err'):.3f}")
                y = np.array([r["H_T"] for r in sub]); g = np.array([r["H_gibbs"] for r in sub]); g0 = np.array([r["H_gibbs_d0"] for r in sub]); hm = np.array([r["Hmin"] for r in sub])
                print(f"   MAE Gibbs(final d)={np.abs(y-g).mean():.3f}  MAE Gibbs(initial d)={np.abs(y-g0).mean():.3f}  MAE history(min H)={np.abs(y-hm).mean():.3f}  corr(final d)={np.corrcoef(y,g)[0,1]:.3f}")
