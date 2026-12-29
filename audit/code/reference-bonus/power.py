"""Design sensitivity. No fitted neutral arms, trajectories or individual run inputs."""
from math import sqrt
import numpy as np
from scipy.optimize import brentq
from scipy.stats import binom, binomtest, nct, norm, t

# Historical paired PLUS differences at 300, never neutral forecasts.
SCENARIOS = {"sorting": (.69280017,.94907916), "number": (.35436885,.32967881)}
RNG = np.random.default_rng(2719001)


def threshold(n):
    return next((w for w in range(n//2+1,n+1)
                 if binomtest(w,n,.5).pvalue <= .05),n+1)


def signpower(n, p):
    return binom.sf(threshold(n)-1,n,p)


def tpower(n, effect_sd):
    q = t.ppf(.975,n-1)
    shift = sqrt(n)*effect_sd
    return nct.sf(q,n-1,shift)+nct.cdf(-q,n-1,shift)


def paired_mc(n, mu, sigma, rho, scale=1., retention=.5, reps=50000):
    # Coupling the two paired differences keeps all four cells in one block.
    # This is sufficient for the two estimands used here.
    x,y = RNG.standard_normal((2,reps,n))
    plus = mu+sigma*x
    zero = mu*retention+sigma*scale*(rho*x+sqrt(1-rho*rho)*y)
    contrast = plus-zero
    pos = (zero>0).sum(axis=1)>=threshold(n)
    detect = abs(contrast.mean(1))*sqrt(n)>t.ppf(.975,n-1)*contrast.std(1,ddof=1)
    return np.array([pos.mean(), detect.mean(), (pos&detect).mean()])


def sensitivity():
    for n in (20,30):
        cutoff = threshold(n)
        assert cutoff == {20:15,30:21}[n]
        p80 = brentq(lambda p: signpower(n,p)-.8,.5,1.)
        mde = brentq(lambda d: tpower(n,d)-.8,0,1)
        print(f"n={n} cutoff={cutoff} p80={p80:.5f} interaction 80% MDE/SD={mde:.5f}")
        print("p=.50,.60,.65,.70,.75,.80,.85  directional power",
              np.round([signpower(n,p) for p in (.5,.6,.65,.7,.75,.8,.85)],4))
        for task,(mu,s) in SCENARIOS.items():
            print(task,"normal location sensitivity, neutral SD/plus SD | sign power at 0.25,0.5,0.75,1 x historical mean | neutral 80% MDE")
            for scale in (.75,1,1.25):
                print(scale,np.round([signpower(n,norm.cdf(k*mu/(scale*s)))
                                     for k in (.25,.5,.75,1)],4),round(norm.ppf(p80)*scale*s,4))
            print("interaction: scale rho SD half-width@SD 80%MDE power@half historical mean")
            for scale in (.75,1,1.25):
                for rho in (-.5,0,.5,.8):
                    sd = s*sqrt(1+scale**2-2*rho*scale)
                    half = t.ppf(.975,n-1)*sd/sqrt(n)
                    power = tpower(n,mu/(2*sd))
                    print(scale,rho,np.round([sd,half,mde*sd,power],4))
                    if scale==1:
                        mc = paired_mc(n,mu,s,rho)
                        target = [signpower(n,norm.cdf(.5*mu/s)),power]
                        np.testing.assert_allclose(mc[:2],target,atol=.01)
                        print("  MC sign / two-sided interaction / both",mc.round(4))
        print("budget per task n, jobs, updates, projection, operating, maximum")
        print(n,4*n,4*n*600,round(4*n*(75+600*.250714+3*3.66214)/3600,4),
              round(4*n*4.5/60,4),4*n*6/60)


if __name__ == "__main__":
    assert __debug__
    sensitivity()
