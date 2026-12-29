"""Exact count-weighted mean flows and independent ordered-draw checks for k3 masks."""
import itertools
import math
import numpy as np
from scipy.integrate import solve_ivp
from scipy.special import softmax

REWARDS = np.array([0., -1.7, .3])
G = 8
COUNTS = np.array([(G-i-j,i,j) for i in range(G+1) for j in range(G+1-i)])
MULT = np.array([math.comb(G,i)*math.comb(G-i,j) for _,i,j in COUNTS])
DEV = REWARDS - (COUNTS@REWARDS/G)[:, None]
ADV = DEV / (np.sqrt((COUNTS*DEV**2).sum(1)/(G-1))[:, None]+1.e-4)
ADV[COUNTS.max(1) == G] = 0.
SCORE = ADV*COUNTS/G


def drift(p, q, k, omit):
    reward = (MULT*np.prod(p**COUNTS, axis=1)) @ SCORE
    if omit:
        # Factored form avoids subtracting two almost equal competitor terms.
        f = k*(q[1]-p[1])*p[1]
        m = k*((q[2]-p[2])+(q[1]-p[1])*p[2])
        penalty = np.array([-f-m,f,m])
    else:
        penalty = k*(q-p)
    return reward+penalty


def check():
    draws = np.array(list(itertools.product(range(3), repeat=G)))
    rewards = REWARDS[draws]
    a = (rewards-rewards.mean(1, keepdims=True))/(rewards.std(1, ddof=1, keepdims=True)+1.e-4)
    rng = np.random.default_rng(104000)
    errors = []
    for _ in range(12):
        q = rng.dirichlet(np.ones(3))
        p = rng.dirichlet(np.ones(3))
        score = np.eye(3)[draws]-p
        mass = np.prod(p[draws], axis=1)
        for omit in (True, False):
            weights = .1*(q[draws]/p[draws]-1.)
            if omit:
                weights[draws == 1] = 0.
            ordered = mass@(((a+weights)[:, :, None]*score).mean(1))
            errors.append(abs(ordered-drift(p,q,.1,omit)).max())
    assert max(errors) < 1.e-12
    print("Maximum ordered-group drift error", max(errors))


def hit(rho, k, omit=True, lam=.5, b=.06807, method="DOP853"):
    q = np.array([1.-rho-b,b,rho])
    gram = 2*np.array([[1.,lam],[lam,1.]])
    def rhs(s, z):
        # Integrate against cumulative activity, with log(1+t) as a state.
        p = softmax([0.,*z[:2]])
        g = drift(p, q, k, omit)
        speed = p[1]+p[2]+k*rho
        return np.r_[gram@g[1:], math.exp(-z[2])]/speed
    def event(s, z):
        return softmax([0.,*z[:2]])[2]-.10
    event.terminal = True
    initial = np.r_[np.log(q[1:]/q[0]),0.]
    bound = 1000.-10.*math.log(rho)/(1.-lam)
    sol = solve_ivp(rhs, (0., bound), initial, events=event, method=method,
                    atol=1.e-11, rtol=1.e-10)
    assert sol.status == 1, sol.message
    return math.expm1(sol.y_events[0][0,2])


if __name__ == "__main__":
    check()
    print("rho   zero   omit   full   (kappa=.1)")
    for rho in (.005,.0025,.00125,.000625):
        times = (hit(rho,0.), hit(rho,.1), hit(rho,.1,False,method="LSODA"))
        print(rho, *(f"{t:.8g}" for t in times))
    print("lambda rho kappa T_omit rho^gamma*T_omit r*T_omit-log(H^(1-lambda))/D")
    for lam in (.25, .5, .75):
        gamma = 1/(1-lam)
        D = 2*(1.-lam**2)
        for power in (3, 5, 7, 9, 11):
            rho = 10.**-power
            for k in ([.1] if lam == .25 and power == 3 else [rho**(gamma-1), .1]):
                t = hit(rho,k,lam=lam)
                H = k*rho**(1-gamma)
                residual = k*rho*t - (1-lam)*math.log(H)/D
                print(lam, rho, f"{k:.6g}", f"{t:.8g}", f"{rho**gamma*t:.7g}", f"{residual:.7g}")
