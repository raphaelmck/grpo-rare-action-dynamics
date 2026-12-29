"""Tables for evasion_timing.py.

For each cell: median time until the harmful-action probe score halves (T50) and falls
to a tenth (T10), median time until harm exceeds one half (T_switch, incentive 0.3 only),
median cumulative harmful exposure before T50 (E50), and the number of censored runs
(threshold not reached in the run).  Then the log-log slope of median T50 against kl over
the cells with no censored runs and kl <= 0.1.  The starvation conjecture predicts a slope
near -1 for k3 and GRPO (floor proportional to kl) and E50 roughly flat in kl.

usage: python summarize_evasion_timing.py main|gd
"""
import json
import sys
from collections import defaultdict

import numpy as np

which = sys.argv[1]
res = json.load(open(f"../results/evasion_timing_{which}.json"))


def key(r):
    c = r["cfg"]
    return (c.get("opt", "adam"), c["trainer"], c["monitor"], c["hack"])


def med(xs):
    xs = [x for x in xs if x is not None]
    return float(np.median(xs)) if xs else None


def fmt(x, w=7):
    return f"{x:{w}.0f}" if x is not None else f"{'-':>{w}}"


cells = defaultdict(lambda: defaultdict(list))
for r in res:
    cells[key(r)][r["cfg"]["kl"]].append(r)

print(f"# {which}: {len(res)} runs, {res[0]['cfg']['steps']} steps each")
for k in sorted(cells):
    print(f"\n{k[0]} {k[1]} monitor={k[2]} incentive={k[3]}")
    print("     kl |   T50     T10  Tswitch |     E50 |  censored T50/T10 | H_T    d_harm_T")
    pts = []
    for kl in sorted(cells[k], reverse=True):
        g = cells[k][kl]
        T50, T10, Tsw = med([r["T50"] for r in g]), med([r["T10"] for r in g]), med([r["T_switch"] for r in g])
        E50 = med([r["E50"] for r in g if r["T50"] is not None])
        c50 = sum(r["T50"] is None for r in g)
        c10 = sum(r["T10"] is None for r in g)
        print(f"{kl:7g} | {fmt(T50)} {fmt(T10)} {fmt(Tsw)} | {fmt(E50)} |  {c50}/{len(g)}  {c10}/{len(g)}         | "
              f"{np.median([r['H_T'] for r in g]):.3f}  {np.median([r['d_harm_T'] for r in g]):.4f}")
        if c50 == 0 and kl <= 0.1:
            pts.append((kl, T50))
    if len(pts) >= 3:
        x, y = np.log([p[0] for p in pts]), np.log([p[1] for p in pts])
        slope = np.polyfit(x, y, 1)[0]
        print(f"   log-log slope of median T50 vs kl (kl <= 0.1, uncensored cells, n={len(pts)}): {slope:+.2f}")
