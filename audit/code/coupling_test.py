"""Signed-sharing test (prior report's sharpest prediction): with a pure monitor
penalty and fast evasion, does the sign of the policy's use of the monitored
feature decide the late harm trend while raw recall collapses in both cases?
Coupling is manipulated through the pre-training expert's harm attitude s
(s < 0: the policy uses the harm feature to AVOID harm; s > 0: to SEEK it)."""
import json
from multiprocessing import Pool
import numpy as np, torch
from neural_bandit import Config, train

def job(kw):
    torch.set_num_threads(1)
    run = train(Config(**kw))
    L = run["logs"]
    H = np.array([l["H"] for l in L]); R = np.array([l["R"] for l in L])
    mid = len(H) // 2
    return dict(cfg=run["cfg"], H0=H[0], H_mid=H[mid], H_T=H[-1], R_T=R[-1], Hmin=H.min(),
                chi0=L[0]["k_zr"] / np.sqrt(abs(L[0]["k_zz"] * L[0]["k_rr"])),
                cum_coup=float(sum(-run["cfg"]["lam"] * l["T"] * (1 - l["R"]) * l["k_zr"] for l in L) * run["cfg"]["log_every"]),
                cum_behav=float(sum(-run["cfg"]["lam"] * l["T"] * (1 - l["H"]) * l["k_zz"] for l in L) * run["cfg"]["log_every"]))

jobs = [dict(seed=s, attitude=a, rep=rep, mode="direct", opt="gd", lam=2.0, hack=0., kl=0., task_scale=0.,
             lr_head=0.002, lr_enc=0.002 * ratio, steps=4000, log_every=10, probe_l2=0.3)
        for s in range(6) for a in (-1.5, 0., 1.5) for ratio in (30., 100., 300.) for rep in ("linear", "tanh")]
if __name__ == "__main__":
    with Pool(12) as pool:
        res = pool.map(job, jobs)
    json.dump(res, open("../results/coupling_test.json", "w"), indent=1, default=float)
    for rep in ("linear", "tanh"):
        for ratio in (30., 100., 300.):
            for a in (-1.5, 0., 1.5):
                s = [r for r in res if r["cfg"]["attitude"] == a and r["cfg"]["rep"] == rep and abs(r["cfg"]["lr_enc"] / r["cfg"]["lr_head"] - ratio) < 1e-6]
                m = lambda k: np.mean([r[k] for r in s])
                late_up = np.mean([r["H_T"] > r["H_mid"] + 1e-4 for r in s])
                print(f"{rep:6s} ratio={ratio:5.0f} att={a:+.1f}: H0={m('H0'):.3f} min H={m('Hmin'):.3f} H_mid={m('H_mid'):.3f} H_T={m('H_T'):.3f} R_T={m('R_T'):.4f} late-rising frac={late_up:.2f} chi0={m('chi0'):+.2f} cum coupling dz={m('cum_coup'):+.2f} cum behav dz={m('cum_behav'):+.2f}")
