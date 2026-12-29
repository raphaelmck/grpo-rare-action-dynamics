"""Probe the audit-schedule threshold in Proposition C (late-switched power laws)."""
import math, sys, json
import numpy as np
from scalar_model import Feature, simulate
T = np.array([1e6, 1e9, 1e12, 1e20, 1e30, 1e45, 1e60])
res = {}
gam = 0.1
print("Late-switched open-loop power-law audits a(t)=c*(1+t/t0)^(-xi), smoothly switched on at t0=1e6, gamma=0.1, L=3")
for c in (0.5, 0.05):
    for xi in (0.8, 0.85, 0.88, 0.92, 0.95, 1.0):
        aud = lambda t, s, xi=xi, c=c: c * (1. + t / 1e6) ** (-xi) / (1. + (1e6 / (1. + t)) ** 8)
        r = simulate(Feature("product", 3), np.ones(3), gamma=gam, t_eval=T, audit=aud, rtol=1e-9, atol=1e-12)
        res[f"c={c} xi={xi}"] = dict(H=r["H"].tolist(), S=r["S"].tolist(), cum_a=r["cum_a"].tolist())
        print(f"  c={c} xi={xi}: H =", np.round(r["H"], 4), " int a(end) = %.3g" % r["cum_a"][-1])
print("Feedback schedule a=exp(-0.95 S) from t0=1e6: S vs log t and t*a(t)")
aud = lambda t, s: math.exp(-0.95 * s) / (1. + (1e6 / (1. + t)) ** 8)
r = simulate(Feature("product", 3), np.ones(3), gamma=gam, t_eval=T, audit=aud, rtol=1e-9, atol=1e-12)
for k, t in enumerate(T):
    print(f"  t={t:.0e} S={r['S'][k]:.2f} ln t={math.log(t):.2f} a={math.exp(-0.95*r['S'][k]):.2e} t^0.95*a={t**0.95*math.exp(-0.95*r['S'][k]):.3g} H={r['H'][k]:.4f}")
print("gamma -> 0: crossing time of H back above H(0), depth 3")
for gam2 in (0.03, 0.02, 0.015, 0.01):
    import numpy as np
    from scipy.special import expit
    TT = np.logspace(0, 300, 1201)
    r = simulate(Feature("product", 3), np.ones(3), gamma=gam2, t_eval=TT, rtol=1e-9, atol=1e-11)
    H0 = expit(gam2)
    i = int(np.argmin(r["H"])); after = np.flatnonzero(r["H"][i:] >= H0)
    tc = TT[i + after[0]] if after.size else float("inf")
    print(f"  gamma={gam2}: Hmin={r['H'].min():.4f} log10 t_cross={np.log10(tc):.1f}  gamma^2*ln t_cross={gam2**2*np.log(tc):.4f} gamma*ln={gam2*np.log(tc):.3f}")
    res[f"cross {gam2}"] = float(np.log10(tc))
json.dump(res, open("../results/probe_audit.json", "w"), indent=1)
