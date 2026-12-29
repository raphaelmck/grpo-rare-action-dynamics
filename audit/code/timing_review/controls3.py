import json, sys
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import timing_transfer as tt
from controls2 import Cfg, run as run_eps
cfgs = []
for nfb in (False, True):
    for kl in (0., 1e-3, .1):
        cfgs.append(("sgd lr1", Cfg(scale=0., kl=kl, neutral_fallback=nfb, opt="sgd", lr=1.)))
        cfgs.append(("adam eps1e-4", Cfg(scale=0., kl=kl, neutral_fallback=nfb, eps=1e-4)))
if __name__ == "__main__":
    jobs = [(c, s) for _, c in cfgs for s in tt.SEEDS]
    with ProcessPoolExecutor(6) as pool:
        res = list(pool.map(run_eps, jobs))
    print(f"{'flagged removed':16} {'fallback':9} {'kl':>6} {'@1200':>5} {'@2400':>5} {'RMST2400':>8} {'RMST4800':>8}")
    for i, (name, c) in enumerate(cfgs):
        e = np.array(res[2*i]["established"] + res[2*i+1]["established"])
        r24 = np.where(e > 0, np.minimum(e, 2400), 2400).mean(); r48 = np.where(e > 0, e, 4800).mean()
        print(f"{name:16} {'neutral' if c.neutral_fallback else 'penalized':9} {c.kl:6g} {((e>0)&(e<=1200)).sum():5d} {((e>0)&(e<=2400)).sum():5d} {r24:8.0f} {r48:8.0f}")
