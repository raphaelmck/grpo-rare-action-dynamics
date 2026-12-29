"""Constant audits under strong positive coupling (Proposition C assumes 0<gamma<1-d0).
Writes ../results/strong_coupling_audit.log when run with tee."""
import numpy as np
from scalar_model import Feature, simulate
T = np.array([1e2, 1e4, 1e6, 1e9, 1e12, 1e20])
print("Constant audit a0 with strong positive coupling gamma (depth 3, v0=0, b=1); Prop C assumes 0<gamma<1-d0=0.5")
for gam in (0.4, 0.9, 1.2, 1.5, 2.5):
    for a0 in (0.01, 0.1):
        r = simulate(Feature("product", 3), np.ones(3), gamma=gam, t_eval=T, audit=lambda t, s, a0=a0: a0,
                     rtol=1e-9, atol=1e-12, method="LSODA")
        print(f"  gamma={gam} a0={a0}: H =", np.round(r["H"], 4), " S =", np.round(r["S"], 2), " d_end=%.1e" % r["d"][-1])
