# CPU study · stochastic emergence

28 December 2026 · [Theorem](CORE.md) · [Proofs](PROOFS.md) · [Neural design](NEURAL_TEST.md)

[num] This study tests the zero-KL extensions. The older [rarity study](../RARITY_VALIDATION.md) already tests the k3 crossover and Adam/AdamW controls. Its independent-logit slopes of 1.997 at zero and 1.017 at fixed positive penalty used a decreasing step. No neural outcomes entered the simulations below. These are checks on derivations and an explicit finite-range calibration, with no external registration.

![Independent logits, nonlinear geometry and the critical distribution](clock.png)

[Vector figure](clock.svg). A and B use medians and 10–90% **path** bands. C uses the empirical distribution of scaled log first hitting times and independent draws from the predicted limit.

## 1. Exponent and geometry

Use a fixed total initial inferior mass .15, split equally across k alternatives, winner rarity $\rho=10^{-3},10^{-4},\ldots,10^{-7}$, and remaining mass on the incumbent. Rewards −1.7 for all inferior actions, 0 incumbent, +.3 winner. In [simulate.cpp](simulate.cpp) a mixed two-draw group contributes signed magnitude $1/\sqrt8$ to each of the two indicated logit coordinates under centered sample-SD advantages without offset. Equal rewards give zero. Each cell has 768 independent streams, fixed step .1, no penalty, and confirmation at 20 consecutive post-step probabilities at least .10. REINFORCE uses one draw, incumbent baseline, and its own score subtraction.

| Model | Predicted power | Median slope over final three levels [95%] | Four adjacent slopes |
|---|---:|---:|---|
| 1 inferior, independent logits | 2 | 1.995 [1.988, 2.004] | 2.00, 2.01, 2.01, 1.98 |
| 2 inferior, independent logits | 3 | 3.001 [2.986, 3.014] | 2.97, 3.00, 2.99, 3.01 |
| 3 inferior, independent logits | 4 | 4.017 [3.999, 4.035] | 3.97, 3.97, 3.99, 4.04 |
| Smooth, limiting slope .25 | 4/3 | 1.341 [1.333, 1.347] | 1.36, 1.33, 1.33, 1.35 |
| Smooth, limiting slope .625 | 8/3 | 2.656 [2.641, 2.670] | 2.61, 2.69, 2.65, 2.67 |
| REINFORCE, independent logits | 2 | 1.999 [1.988, 2.010] | 2.02, 2.00, 2.00, 2.00 |

For three equally spaced log rarities the OLS slope equals the endpoint secant. Intervals use 4,000 independent within-cell resamples of path medians at those endpoints. These are pointwise Monte Carlo intervals without multiplicity adjustment. The theory predicts a limiting exponent. It does not assert that a finite-range slope equals that exponent. The two smooth models use the arctangent profile in [Boundaries §1](BOUNDARIES.md) with c=2. Both start at the identical Gram $(1,.5;.5,2.25)$, predicting power two if frozen. Their widely separated slopes rule out that shortcut in this construction.

**How very long paths were simulated.** Sample a geometric number of groups before the next change, then its conditional type. With F the total inferior mass, the change probability is $2[F(h+m)+hm]$. An inferior index is chosen proportionally to current mass. Equal-reward groups are skipped even if the labels differ. REINFORCE skips only H draws. All skipped evaluations count toward confirmation. No truncation or censoring entered a fitted slope. At k=3 and the rarest level the median is about $8.79\,10^{23}$ updates. This is a geometric holding-time simulation. Floating-point draws and time storage approximate extremely large integer counts, so the file is for scales and quantiles, not exact final digits. The 500,000-event assertion never bound a path. [checks.py](checks.py) separately used explicit unsimplified feature gradients and every group draw at .02. Direct vs skipped medians were 384 vs 386 and 863.5 vs 865 in the two design arms, empirical CDF distances .011 and .021.

## 2. Fixed-step distribution

[critical.cpp](critical.cpp) separately enumerates **all** mixed counts with multinomial probabilities in log space, including F,M groups and three-way groups. Set $A=B=1,C=2$, $G=2,8$, same rewards, $\eta=G\sqrt G/(G-1)$, yielding lone jumps $a_1=1,a_2=2$. This large step deliberately tests the **first-hit** distribution. It does not use a streak. Each row has 4,096 independent paths to .10. The reference law is $.15\sum_{j\ge0}e^{-j}E_j$ with independent unit exponentials, mean .23730 and SD .16131. CDF distances use a separate 65,536 draws and 36 terms (expected omitted tail below $6\times10^{-17}$).

| G | Rarity | Mean of scaled log time | SD | CDF distance |
|---:|---:|---:|---:|---:|
| 2 | .01 | .23386 | .16989 | .0384 |
| 2 | .0025 | .23261 | .16224 | .0281 |
| 2 | .000625 | .23576 | .15771 | .0114 |
| 2 | .00015625 | .24032 | .16679 | .0123 |
| 8 | .01 | .22722 | .16620 | .0540 |
| 8 | .0025 | .22956 | .15815 | .0260 |
| 8 | .000625 | .23467 | .16286 | .0240 |
| 8 | .00015625 | .23909 | .16532 | .0106 |

These are sample statistics of $\rho\log(1+T)$, never estimates of $ET$. The latter is infinite for sufficiently small rarity by [Proofs §4](PROOFS.md). A separate restricted-pair Python check, which skips F,M, was run before extending the proof to ordinary groups. Its CDF distances fell from .056 to .008. That simplified chain alone would not have verified the ordinary update.

Below the boundary, a step sensitivity check took 1,536 streams at each step with independent logits, one loser, two draws, $\rho=10^{-5}$. The predicted vanishing-step constant for $\rho^2T$ is .030052. The empirical 10/50/90% quantiles were [.01663,.03306,.06371] at .2, [.02222,.03093,.04291] at .05 and [.02561,.03040,.03545] at .0125. This illustrates both the spread at fixed step and the improvement in concentration. It does not prove a central limit theorem.

## 3. Checks, forecasting and reproduction

[Full statistics](stats.txt) · [Independent checks](checks.txt) · [Ordinary paths](paths.csv) · [Critical paths](critical.csv). The tables also retain 8,192 independent paths per geometry and rarity for the [prospective calibration](NEURAL_TEST.md). Its no-offset two-draw expected drift is exactly $\sqrt2(-f(1-f)+\lambda m(1-m),-\lambda f(1-f)+m(1-m))$ for the designated Gram, explaining the separate finite-flow solver. Flow crossings, finite-step sampled confirmation and the asymptotic equivalent are all reported separately. An enumeration of all four-draw REINFORCE batches at three baselines checks equal mean gradients and different sample signs. The rotation test recomputes both raw Grams and the three pairs of normalized directions. No general Adam claim follows.

Run from this directory using **bash reproduce.sh**. It compiles two small C++17 programs into a temporary directory, regenerates derived data and figures here and checks [hashes](replay.sha256) for both path tables, numerical outputs and the dated neural record. [Analysis](analyze.py) · [Plot](figure.py) · [Run script](reproduce.sh). Apple clang 21, Python 3.12.13, NumPy 2.5.5, SciPy 1.18.1, Matplotlib 3.11.2. Cross-library floating-point differences can alter hashes. The local end-to-end rerun passed. CPU only.
