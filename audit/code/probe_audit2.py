"""(i) Small-amplitude late open-loop power-law audits; (ii) gamma -> 0 crossing
time via the reduced ODE in the feature variable S (depth 3, balanced, unaudited)."""
import math, json
import numpy as np
from scipy.integrate import solve_ivp
from scipy.special import expit, log1p
from scalar_model import Feature, simulate
res = {}
T = np.array([1e6, 1e9, 1e12, 1e20, 1e30, 1e45, 1e60])
print("Open-loop audits c*(1+t/t0)^(-xi), smooth switch-on at t0=1e6 (d(t0)~1.8e-8), gamma=0.1, L=3")
for c in (1e-8, 1e-7, 1e-6):
    for xi in (0.8, 0.85, 0.95, 1.0):
        aud = lambda t, s, xi=xi, c=c: c * (1. + t / 1e6) ** (-xi) / (1. + (1e6 / (1. + t)) ** 8)
        try:
            r = simulate(Feature("product", 3), np.ones(3), gamma=0.1, t_eval=T, audit=aud, rtol=1e-9, atol=1e-13, method="LSODA")
            res[f"c={c} xi={xi}"] = r["H"].tolist()
            print(f"  c={c:.0e} xi={xi}: H =", np.round(r["H"], 4), " int a=%.3g" % r["cum_a"][-1])
        except RuntimeError as e:
            print("  failed", c, xi, e)

print("gamma -> 0 non-uniformity (reduced ODE in S; depth 3; v0=0, b=1, alpha=beta=1)")
def cross(gam, Smax=2e4):
    b = 1.
    H0 = expit(gam * 1.)
    def rhs(S, y):
        v, tau = y
        H = expit(v + gam * S); d = expit(b - S)
        B = 1 - d - gam * (1 - H)
        K = 3 * S ** (4. / 3.)
        dv = -(1 - H) / (B * K)
        # d tau / dS = 1/(t * H d B K), t = e^tau
        logrhs = -tau + np.logaddexp(0., S - b) - math.log(H * B * K)
        return [dv, math.exp(logrhs)]
    def ev(S, y):
        return expit(y[0] + gam * S) - H0
    ev.terminal = False
    sol = solve_ivp(rhs, [1., Smax], [0., 0.], method="LSODA", rtol=1e-10, atol=1e-12, events=ev, dense_output=True)
    # crossing after the minimum (first event with positive slope)
    Sc = [s for s in sol.t_events[0] if s > 1.5]
    if not Sc:
        return None
    Sc = Sc[0]
    tau = sol.sol(Sc)[1]
    return Sc, tau
for gam in (0.1, 0.05, 0.03, 0.02, 0.01, 0.005):
    out = cross(gam)
    if out:
        Sc, tau = out
        print(f"  gamma={gam}: crossing at S={Sc:.1f}, ln t={tau:.1f} (log10 t={tau/math.log(10):.1f}); gamma*S_cross={gam*Sc:.3f}")
        res[f"cross {gam}"] = dict(S=Sc, ln_t=tau)
json.dump(res, open("../results/probe_audit2.json", "w"), indent=1)
