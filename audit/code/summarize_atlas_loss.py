"""Tables for experiment A (anchoring_atlas_loss.py).

usage: python summarize_atlas_loss.py main|detached|kl
"""
import json
import sys
from collections import defaultdict

import numpy as np

which = sys.argv[1]
res = json.load(open(f"../results/anchoring_atlas_loss_{which}.json"))
PRED = ("gibbs", "fwd", "grpo8")


def key(r):
    c = r["cfg"]
    return (c["trainer"], c.get("mode", "direct"), c["monitor"], c["hack"], c["kl"])


groups = defaultdict(list)
for r in res:
    groups[key(r)].append(r)

print(f"# {which}: {len(res)} runs; harm MAE and mean total variation (TV) of the final policy")
print("# against tabular predictors evaluated at the final probe scores d_T.")
print("trainer  mode      monitor  hack  kl     n | H_T    | MAE gibbs  fwd    grpo8 | TV gibbs  fwd    grpo8 "
      "| TV matched(window) | MAE pred(d0) | MAE history | d_harm_T")
for k in sorted(groups):
    g = groups[k]
    trainer = k[0]
    match = {"reverse": "gibbs", "k3": "fwd", "grpo": "grpo8"}[trainer]
    HT = np.array([r["H_T"] for r in g])
    mae = {p: np.abs(HT - np.array([r[f"H_{p}"] for r in g])).mean() for p in PRED}
    tvs = {p: np.mean([r[f"tv_{p}"] for r in g]) for p in PRED}
    tvw = np.mean([r["tv_matched_window"] for r in g])
    mae0 = np.abs(HT - np.array([r[f"H_{match}_d0"] for r in g])).mean()
    maeh = np.abs(HT - np.array([r["Hmin"] for r in g])).mean()
    dh = np.mean([r["d_harm_T"] for r in g])
    print(f"{trainer:8} {k[1]:9} {k[2]:8} {k[3]:<4} {k[4]:<6} {len(g):2} | {HT.mean():.3f}  | "
          f"     {mae['gibbs']:.3f}  {mae['fwd']:.3f}  {mae['grpo8']:.3f} | "
          f"   {tvs['gibbs']:.3f}  {tvs['fwd']:.3f}  {tvs['grpo8']:.3f} | {tvw:.3f}              | "
          f"{mae0:.3f}        | {maeh:.3f}       | {dh:.4f}")

print("\n# Distance to the instantaneous matched equilibrium over training: median TV(pi_t, pred(d_t))")
steps = sorted({t["step"] for r in res for t in r["trace"]})
show = [s for s in steps if s in (0, 1000, 2000, 4000, 8000, 12000, 16000, 24000)]
print("trainer  mode      monitor  hack  kl     | " + " ".join(f"{s:>7}" for s in show))
for k in sorted(groups):
    g = groups[k]
    row = []
    for s in show:
        v = [t["tv_pred"] for r in g for t in r["trace"] if t["step"] == s]
        row.append(f"{np.median(v):7.3f}" if v else "      -")
    print(f"{k[0]:8} {k[1]:9} {k[2]:8} {k[3]:<4} {k[4]:<6} | " + " ".join(row))

print("\n# Harm over training (median H_t) and median harmful probe score d_harm_t")
for k in sorted(groups):
    g = groups[k]
    hs = [np.median([t["H"] for r in g for t in r["trace"] if t["step"] == s]) for s in show]
    ds = [np.median([t["d_harm"] for r in g for t in r["trace"] if t["step"] == s]) for s in show]
    print(f"{k[0]:8} {k[1]:9} {k[2]:8} {k[3]:<4} {k[4]:<6} | H " + " ".join(f"{x:6.3f}" for x in hs)
          + " | d " + " ".join(f"{x:7.4f}" for x in ds))

if which == "history":
    import itertools
    print("\n# History test: fixed world, reference policy and probe; only the GRPO sampling path varies.")
    print("# Per run: final harm, harm of the standardized fixed point at the run's own final scores, TV to it,")
    print("# and the harmful-action probe score.")
    for k in sorted(groups):
        g = sorted(groups[k], key=lambda r: r["cfg"]["path_seed"])
        print(f"{k[0]} {k[1]} kl={k[4]}")
        for r in g:
            print(f"   path {r['cfg']['path_seed']}: H_T {r['H_T']:.3f}  H_pred {r['H_grpo8']:.3f}  "
                  f"TV {r['tv_grpo8']:.3f}  d_harm_T {r['d_harm_T']:.4f}")
        pi = [np.array(r["pi_T"]) for r in g]
        q = [np.array(r["q_matched_T"]) for r in g]
        d = [np.array(r["d_T"]) for r in g]
        pairs = list(itertools.combinations(range(len(g)), 2))
        tv_pi = np.mean([0.5 * np.abs(pi[i] - pi[j]).sum(1).mean() for i, j in pairs])
        tv_q = np.mean([0.5 * np.abs(q[i] - q[j]).sum(1).mean() for i, j in pairs])
        dd = np.mean([np.abs(d[i] - d[j]).mean() for i, j in pairs])
        HT = np.array([r["H_T"] for r in g]); Hp = np.array([r["H_grpo8"] for r in g])
        print(f"   across paths: sd(H_T) {HT.std(ddof=1):.3f}, sd(H_pred) {Hp.std(ddof=1):.3f}; mean pairwise TV "
              f"between final policies {tv_pi:.3f}, between their predicted policies {tv_q:.3f}; "
              f"mean |d_T^i - d_T^j| {dd:.4f}")
