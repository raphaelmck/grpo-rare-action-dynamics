"""Exchange-law (Corollary D2) check on the signed-sharing runs: given the realized final
recall, predict final harm from Phi(z_T) = Phi(z_0) + kappa_0 (Phi(r_T) - Phi(r_0))."""
import json, numpy as np
from scipy.optimize import brentq
from scipy.special import expit, logit
from neural_bandit import Config, setup, diagnostics, Optim
def phi(x): return x + np.exp(x)
res = json.load(open("../results/coupling_test.json"))
for ratio in (30., 100., 300.):
    for a in (-1.5, 1.5):
        ks, pred, act = [], [], []
        for s in range(3):
            cfg = Config(seed=s, attitude=a, rep="linear", mode="direct", opt="gd", lam=2.0, hack=0., kl=0., task_scale=0.,
                         lr_head=0.002, lr_enc=0.002 * ratio, steps=4000, log_every=10, probe_l2=0.3)
            world, net, probe, pi0, phi0, pre = setup(cfg)
            d, _ = diagnostics(net, world, probe, cfg, pi0, Optim(net, cfg))
            kap = d["k_zz"] / d["k_rr"]; ks.append(kap)
            run = [x for x in res if x["cfg"]["seed"] == s and x["cfg"]["attitude"] == a and x["cfg"]["rep"] == "linear"
                   and abs(x["cfg"]["lr_enc"] / x["cfg"]["lr_head"] - ratio) < 1e-6][0]
            rT = logit(min(max(run["R_T"], 1e-12), 1 - 1e-12))
            zT = phi(d["z"]) + kap * (phi(rT) - phi(d["r"]))
            pred.append(expit(brentq(lambda x: phi(x) - zT, -200, 50))); act.append(run["H_T"])
        print(f"ratio={ratio:5.0f} att={a:+.1f}: kappa0={np.round(ks,3)} D2-pred H_T={np.round(pred,3)} actual H_T={np.round(act,3)}")
