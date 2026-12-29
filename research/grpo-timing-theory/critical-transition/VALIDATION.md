# Numerical validation of the critical window

28 December 2026 · [Theorem](THEOREM.md) · [Proofs](PROOFS.md) · [Complete numerical output](stats.txt)

[num] CPU simulations of a three-action affine policy only. The development grids are retrospective checks. The final mixed-pair contrast was recorded **after** those grids and **before** its own runs. No neural or GPU results enter.

![Fixed-budget incidence, eventual success and the matched control](transition.png)

Panels A and B use G=2 and rarity .00125. Lines are the outer limit, points are measured values. Panel B's dotted line marks the vanishing-step leading boundary. Panel C uses a separate coupling and budget. Error bars in B and C are pointwise normal approximations ±1.96 Monte Carlo SE.

## Design

Rewards H,F,M are 0,−1.7,+.3. Initial F probability b=.25, A=1,C=2 and $B=1+c\rho$. Fresh on-policy groups use sample SD with no offset. The endpoint is **first** post-step winner mass of at least .10. Rate time is η times the number of groups. We report the lone F jump $s_1=\eta(G-1)/(G\sqrt G)$, so that the lone M jump is $2s_1$. Thus $q=e^{-s_1},\ c_*=4,\ \sigma\sqrt\eta=\sqrt{s_1/2}$. These large dynamic ranges require elapsed update counts to be represented implicitly.

## 1. Fixed-step distribution and mass at infinity

[study.cpp](study.cpp) enumerates every mixed multinomial group in log space, draws from the conditional law and adds the geometric holding time in log space. No other group approximation is used except machine precision (when the waiting probability is below $e^{-35}$ the log geometric parameter uses its first-order equivalent). 4,096 independent paths per cell, 27 cells. [Path table](outer.csv). The event field distinguishes a hit from a probabilistically certified no-hit classification. Infinity in these tables does not stand for a fixed administrative cap.

For positive δ we terminate a path unsuccessfully only if
$$
 \frac{m/f}{h^{G-1}(1-e^{-\delta u_{\min}})}\le10^{-9}
$$
where $u_{\min}$ is the smallest positive U increment on a mixed group without M. Indeed any M draw before the next H,F change has probability at most $Gm/(Gfh^{G-1})$. On the no-M path h increases, m decreases, and m/f falls by at least the indicated geometric factor per change. A union bound gives the displayed upper bound on **any** later M draw, hence on later success. No path reached the event-count assertion. At δ≤0 all simulated paths hit. The simulator does not infer a permanent failure from waiting too long.

| G | Lone F jump | c | Limiting success | Observed .020 | .005 | .00125 |
|---:|---:|---:|---:|---:|---:|---:|
| 2 | 1 | −4 or 0 | 1 | 1 | 1 | 1 |
| 2 | 1 | 2 | .7367 | .7295 | .7339 | .7356 |
| 2 | 1 | 4 | .3467 | .3489 | .3516 | .3381 |
| 2 | 1 | 6 | .1693 | .1763 | .1592 | .1799 |
| 2 | .25 | 2 | .9682 | .9631 | .9631 | .9622 |
| 2 | .25 | 4 | .4221 | .3677 | .4063 | .4128 |
| 2 | .25 | 6 | .0933 | .0596 | .0840 | .0874 |
| 8 | 1 | 4 | .3467 | .3030 | .3328 | .3479 |

Pointwise binomial SE ≤.00782. The empirical CDF sup distance includes all finite hitting times and the limiting success fraction. Across cells at .020 it ranges from .0338 to .0883. At .00125 it ranges from .0071 to .0227. The largest error at .020 occurs at G=2, jump .25 and c=2. At scaled budget .25 the limiting incidence .1932 misses the actual .2803, even though eventual incidence is close. Transferring the same leading law across matched lone jumps at G=2 and G=8 also misses a .046 difference in eventual incidence at .020, c=4. These are failed finite-range approximations. The large samples leave little room to explain them by Monte Carlo error. No fitted timing multiplier was introduced.

## 2. Joint transition

[inner.cpp](inner.cpp) uses an independent two-draw event implementation. At each mixed event relative probabilities of HF, HM and FM are $1,m/f,m/h$. Repeated HF changes shrink the last two odds geometrically. The code proposes the number of HF steps from a constant upper envelope on the probability of either M pair, then thins at the proposed state. Rejected proposals become HF. It therefore bypasses long HF runs without changing the embedded event law. The goal here is eventual success only.

The two geometric series for m/f and m/h along the HF path are required to be below $10^{-10}$ each for a no-hit classification. Skipping past that point conditions only on absence of qualifying proposals up to it. A hit is also counted when the probability of any future F before hitting is at most $10^{-10}$ along the HM-only path. Indeed at large m/f before the hit, $m/h<1$ and the chance of an F-containing mixed group relative to HM is $(f/m)(1+m/h)\le2f/m$. The ratio f/m shrinks by $\exp(-(1-\delta)s_1)$ per HM update. This early-success rule avoids overflow. An exploratory run without that numerical guard was superseded before reporting. All classification errors here are negligible relative to Monte Carlo uncertainty. [Aggregate counts](inner.csv), 2,048 paths per row.

The table centers at the nominal $c=4$. The unshifted Gaussian gives .5 everywhere. The column labeled race includes d's dependence on δ but suppresses FM as in [Proofs §7](PROOFS.md). The full prediction uses the finite-rarity solution of (2) inside the Gaussian limit. It is an approximation, not an exact stochastic probability.

| ρ | $s_1/\rho^2$ | Observed | Race | Full | Joint limit with first correction |
|---:|---:|---:|---:|---:|---:|
| .025 | 32 | .2036 | .1587 | .2445 | .2525 |
| .0125 | 32 | .2300 | .1587 | .2478 | .2525 |
| .00625 | 32 | .2544 | .1587 | .2500 | .2525 |
| .025 | 4 | .0161 | .0023 | .0252 | .0297 |
| .0125 | 4 | .0229 | .0023 | .0270 | .0297 |
| .00625 | 4 | .0215 | .0023 | .0282 | .0297 |

At ratio .5 both tested rarities had 0/2,048 successes. That sample cannot measure a predicted probability of order $10^{-8}$. Other offsets in [stats.txt](stats.txt) check both sides of the layer. In particular at .00625, ratio 4 and $c=3.96464$, full predicts .1822, race .0344 and observed .1904. A notable miss for the full approximation is the first row above, an overstatement by .041, about 4.6 empirical SE. The data do not establish an error rate.

**Independent time check.** [budget.cpp](budget.cpp) simulates all three changing pairs and unscaled geometric holding times until each finite deadline, without either permanent-outcome shortcut. At $s_1=32\rho^2,\ c=4$, test (4) at x=.25, .75, 1, via $\log(1+t)=-(\omega/\delta)\log(x\sqrt{s_1/2})$. The asymptotic incidence triple is (.180,.078,.048). Observed triples were (.163,.083,.056), (.173,.085,.056) and (.183,.088,.057) from largest to smallest rarity. The last two thresholds have small positive errors throughout. The three deadlines within a cell reuse the same 2,048 paths. [Budget counts](budget.csv).

## 3. Forward check against the two-color reduction

The [timestamped plan](contrast-plan.txt) fixed the test on 28 December at 13:24:44 UTC. The development data were known. The coupling had not been run. This was an internal record, not an external registration. The code in [contrast.cpp](contrast.cpp) uses separate seeds for the two arms and includes the FM draws in elapsed time even where their update is suppressed. No eventual-failure approximation is used.

At $\rho=.0125,\ \delta=4\rho/(1+4\rho),\ s_1=4\rho^2,\ x=.25$, the two arms share $\log(1+t)=107.8928$. The control has zero deterministic race imbalance. The full model's finite-rarity center is 1.0151555. The estimates below have pointwise 95% Wilson intervals.

| Arm | Forecast | Measured | Absolute error |
|---|---:|---:|---:|
| Full | .7282 | 1,497/2,048 = .7310 [.7113,.7497] | .0028 |
| Suppress FM update | .4013 | 834/2,048 = .4072 [.3861,.4287] | .0059 |

**Both errors were below .05 and the gap exceeded .20**, passing the recorded rule. Difference .3237 with approximate independent 95% interval [.2951,.3524]. [Counts](contrast.csv). The .7282 forecast uses the deterministic finite-rarity center. Using only the first correction gives .7558, which was too high. The exercise tests the importance of actual mixed types in this model. It is not evidence that an early neural-training probe predicts eventual behavior.

**Independent holdout specification, unrun as of this report.** Repeat at .01 with identical formulas and at least 2,048 fresh independent paths per arm. Then $c=3.846153846,\ s_1=.0004,\ \log(1+t)=140.67068$. Forecasts .7334 and .4013. Use the same two .05 tolerances and .20 minimum gap. Generate groups via a geometric waiting time to a non-null pair, validate the conditional type probabilities and count all skipped groups in the budget. A literal training run over this many updates is infeasible. A tabular CPU event simulation is practical. No reference-switch or other ongoing experimental outcomes are needed.

## Reproduction

From this directory run **bash reproduce.sh** with the project environment. [Run script](reproduce.sh) · [Analysis](analyze.py) · [Figure](plot.py) · [Hashes](replay.sha256). C++17 and Python with NumPy, SciPy and Matplotlib. The local rerun reproduced all four result tables, statistics and the plan digest. Cross-platform floating point and RNG implementations can affect hashes. In the CDF series the first 28 terms and 220 factors are used at $q\le e^{-.25}$. For G=2, (2) is integrated backwards for $e^{\delta u}l(u)$ with terminal value $4(1-\delta)/c$ at u=90, where the residual integrand is exponentially small. The CPU tables use no neural weights, experimental data, network services or GPU.
