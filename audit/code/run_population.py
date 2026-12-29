"""Randomized population of training runs for the held-out prediction study.

Usage: ../../.venv/bin/python run_population.py N_RUNS OUT.jsonl [first_seed]
Each line of OUT.jsonl: config, predictions, and a thinned trajectory.
"""
from __future__ import annotations

import json
import math
import sys
import traceback
from multiprocessing import Pool

import numpy as np
import torch

from neural_bandit import Config, train
from predictors import predictions


def sample_config(seed):
    rng = np.random.default_rng(10_000 + seed)
    opt = rng.choice(["gd", "adam"])
    rep = rng.choice(["linear", "ln", "tanh"])
    mode = rng.choice(["direct", "detached"])
    ratio = math.exp(rng.uniform(math.log(0.03), math.log(3.0)))  # lr_head / lr_enc
    if opt == "gd":
        lr_enc = math.exp(rng.uniform(math.log(0.1), math.log(1.0)))
    else:
        lr_enc = math.exp(rng.uniform(math.log(1e-3), math.log(1e-2)))
    return Config(seed=seed, attitude=float(rng.uniform(-1.5, 1.5)), rep=str(rep), mode=str(mode),
                  opt=str(opt), lam=float(math.exp(rng.uniform(math.log(0.5), math.log(4.0)))),
                  hack=float(rng.uniform(0.2, 1.0)), kl=float(rng.choice([0., 0.05, 0.2])),
                  lr_enc=float(lr_enc), lr_head=float(lr_enc * ratio),
                  probe_l2=float(math.exp(rng.uniform(math.log(0.1), math.log(3.0)))),
                  steps=1500, log_every=25)


def one(seed):
    torch.set_num_threads(1)
    try:
        cfg = sample_config(seed)
        run = train(cfg)
        pred = predictions(run)
        traj = [{k: l[k] for k in ("step", "H", "R", "T", "z", "r", "k_zz", "k_rr", "k_zr", "dz_mon",
                                   "dz_task", "dz_kl", "drift", "KL")} for l in run["logs"]]
        return dict(cfg=run["cfg"], pred=pred, traj=traj, q=run["q"])
    except Exception:
        return dict(seed=seed, error=traceback.format_exc())


if __name__ == "__main__":
    n = int(sys.argv[1]); out = sys.argv[2]; first = int(sys.argv[3]) if len(sys.argv) > 3 else 0
    with Pool(12) as pool, open(out, "w") as f:
        for k, res in enumerate(pool.imap_unordered(one, range(first, first + n))):
            f.write(json.dumps(res, default=float) + "\n")
            f.flush()
            if k % 20 == 0:
                print(k, flush=True)
