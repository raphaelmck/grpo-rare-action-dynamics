# How long does a rare rewarded error take to establish?

22 December 2026 · CPU validation [num] · [Manuscript handoff and audit response](RARITY_HANDOFF.md) · [Full numerical output](rarity_check.txt)

**Finding.** In sampled fixed-metric SGD, the four rarest levels gave independent-logit slopes of **1.997 [1.987, 2.008]** at zero penalty and **1.017 [1.008, 1.024]** at κ=.1. Changing only the gradient overlap moved the former slope to 1.494 or 2.656, close to the predicted 1.5 or 8/3. At the neural experiment's starting rarity, .005, the independent-logit median times were still 35% above and 34% below their respective asymptotic equivalents. In the matched tabular Adam controls the slopes changed substantially with fit range, step schedule and decay. The numerical evidence supports the proved SGD limits in their model. It does not establish neural exponents.

![Rarity scaling, deviations from limiting times, and optimizer comparisons](rarity_validation.png)

[Vector figure](rarity_validation.svg) · [Every median and denominator](rarity_summary.csv) · [Local slopes and all fits](rarity_slopes.csv). Panels A and B use a decreasing SGD step. C and D use fixed steps and linear trainable logit offsets. Bands are descriptive pointwise Monte Carlo intervals.

## 1. What needed validation

The [revised Theorem 1](../../manuscript/theory.tex) [proof] gives the scale in **learning-rate time** $t=\eta n$,

$$
 \mathcal L=\min\{\rho^{-\gamma},1/(\rho\kappa^\lambda)\},
 \qquad \lambda=B/A,\quad \gamma=1/(1-\lambda).
$$

It gives vanishing or unit confirmation probability for budgets negligible or diverging relative to this scale. It does not identify a unit prefactor, a sharp probability at comparable budgets, or a finite-grid regression line. For quantitative comparisons we separately use the stronger constants already proved in [THEORY §§4–5](THEORY.md). No new theorem or fitted time multiplier is used.

* The [draft's CPU curves](../../manuscript/cpu_curves.csv) already integrate all 45 group probabilities to deterministic first crossing. Their final adjacent slopes are 1.997 and 1.008. We reuse all 16 independent-logit timing points, adding the .01 endpoint. The [older transition checks](check.txt) give the deterministic approach to the weak-penalty constants. Neither is a stochastic confirmation study.
* At the old fixed step .2 and cap 6,000, [sampled paths](paths.txt) yielded 20/1,024 zero-penalty confirmations at .00125. That cell has no observed median. We retain those results as finite-budget evidence and exclude the old runs from slope fits. The [audit Monte Carlo](../../audit/independent-review/results/mc_theorem1.txt) held $f_0/\rho$ fixed, testing the revised **Theorem 2**. Its file name follows earlier numbering.
* The revised draft also reports a four-level [optimizer stress test](../../manuscript/proofs.tex) with 1,024 paths, cap 200,000, SGD .2 and Adam .015. From .00125 to .000625 its slopes were 1.96/1.10 for SGD and 1.29/.64 for Adam (zero/.1). Our Adam checkpoint on that same doubling gives 1.31/.67. The two further halvings below .000625 materially change the interpretation of the zero-penalty arm. We do not pool these runs or repeat the old fixed-.2 experiment.
* The new study holds $f_0$ fixed, follows the sampled process to the full streak, varies geometry and step schedule, and changes optimizers on the same task.

## 2. Simulation and inference

**Theorem cells.** One prompt, three roles H,F,M, rewards $(0,-1.7,.3)$, $p_0=q=(1-.06807-\rho,.06807,\rho)$, eight fresh independent policy draws per step. Center and divide by sample SD plus .0001, detach and set constant groups to zero advantage. For each observed count use $g_l=n_l A_l/8+d_l-p_l\sum d$ with $d_l=\kappa n_l(q_l/p_l-1)/8$. Keep the sampled penalty, including the honest term. With $x=\log(f/h),y=\log(m/h)$, update $(x,y)$ by $\eta (A g_F+B g_M,B g_F+C g_M)$. Set $A=C=2$, $B=2\lambda$, varying only λ. Each Gram matrix is positive definite with $0<B<\min(A,C)$. λ=1/2 is exactly three independent logits. The scalar choice λ=5/8 is permitted by Theorem 1. The shared two-prompt restriction is separate.

Use $\rho_i=.01/2^i$, $i=0,\ldots,8$, and a step held constant within each path,

$$
 \eta_i=.08\left[\log(100)/\log(1/\rho_i)\right]^2.
$$

This keeps the initial step below the earlier .2 and forces $\eta_i\log(1/\rho_i)\to0$. Its observed product falls from .3684 to .1672, still positive. Test a half-step and a smaller common decreasing schedule separately. The endpoint τ is the twentieth consecutive post-update $m\ge.10$ on the same modeled prompt. Retain the first hit independently. Each reported time uses $\eta_i\tau$, with raw update medians also archived. Regressing raw updates with decreasing steps would include the step schedule in the exponent.

**Samples and censoring.** The final 201 cells comprise 60,864 paths, including sampler checks and optimizer controls. Per level and geometry use 512 independent paths for κ=0 and 256 for κ=.1. Use 192 per weak/intermediate or half-step cell, 256 for fixed-step optimizer cells and 192 per matched decreasing-step control. The cap was $10^{15}$ updates for accelerated zero-penalty SGD and 200 million otherwise. Ten of 192 paths in the smallest-ρ declining-step AdamW zero-penalty cell exceeded the initial 20-million limit. We raised the limit and reran the same streams, retaining those paths. **All 60,864 confirmed**. Maxima were 19,774,132,293 updates overall and 30,546,807 on adaptive methods. Pilot sizing draws were excluded. The final grid extends the weak and positive geometry series to the same nine levels after an initial run. This is numerical validation, without preregistered tests.

**Estimator.** Use the sample median, averaging the middle two observations. The local slope at the rarer endpoint is $\log_2[\operatorname{median}(t_i)/\operatorname{median}(t_{i-1})]$. Report equal-weight least-squares slopes of log median time against log inverse rarity for several ranges. Resample whole paths within cells 5,000 times and recompute each statistic, preserving shared adaptive-arm indices. Intervals are pointwise 2.5th and 97.5th percentiles. They quantify Monte Carlo error conditional on each grid, excluding finite-rarity bias, step bias and model uncertainty. Adjacent slopes share cells. No regression uses censored times or counts rarity levels as independent path replicates.

**Sampling checks.** At κ=0 under SGD an all-H group leaves the parameters unchanged. Sample the number of such groups before a non-H group geometrically with success probability $1-h^8$, advancing the streak on every skipped step. Conditional on a success, the first non-H position j has mass $h^{j-1}(f+m)/(1-h^8)$ and role M probability $m/(f+m)$. Draw the rest independently. At positive κ simulate every step, including all-H penalties. Adam and AdamW always use eight direct draws with no skips. In separate checks at ρ=.005 and η=.05, 2,048 paths per sampler per penalty gave empirical CDF distances .0142 and .0259 versus direct draws. Fast/direct median updates were 4,512/4,500 and 3,359.5/3,343. The checks test distributional agreement. The geometric waiting identity explains why skipping is valid.

## 3. Geometry, step and rarity range [num]

“Early” uses the four largest probabilities (.01 through .00125). “Tail” uses the four smallest (.0003125 through .0000390625). All uses nine levels. These are slopes of the stochastic medians.

| λ | κ | Limit power | Early | All | Tail with 95% interval |
|---:|---:|---:|---:|---:|---:|
| 1/3 | 0 | 1.5 | 1.350 | 1.445 | 1.494 [1.485, 1.501] |
| 1/2 | 0 | 2 | 1.766 | 1.920 | 1.997 [1.987, 2.008] |
| 5/8 | 0 | 2.667 | 2.366 | 2.562 | 2.656 [2.641, 2.670] |
| 1/3 | .1 | 1 | 1.163 | 1.073 | 1.010 [1.003, 1.018] |
| 1/2 | .1 | 1 | 1.251 | 1.104 | 1.017 [1.008, 1.024] |
| 5/8 | .1 | 1 | 1.299 | 1.113 | 1.015 [1.007, 1.022] |
| 1/2 | $10\rho$ | 1.5 | 1.638 | 1.619 | 1.571 [1.563, 1.581] |

The positive-penalty tail intervals still exclude exactly one. This is detectable finite-range deviation, even where the slope is close to one. The weak sequence $\kappa=10\rho$ stays above the crossover while tending to zero. Its final adjacent slope is 1.536 [1.507, 1.561]. It is approaching the intermediate power more slowly.

**Local slopes for independent logits.** Each row halves the preceding probability, starting at .01. The last two columns divide stochastic medians by the independent sharp asymptotic times $T_0=.004279382/\rho^2$ and $T_{.1}=1.264604/\rho$.

| Rarer ρ | κ=0 slope [95%] | κ=.1 slope [95%] | Median / $T_0$ | Median / $T_{.1}$ |
|---:|---:|---:|---:|---:|
| .005 | 1.638 [1.584, 1.689] | 1.345 [1.284, 1.414] | 1.354 | .664 |
| .0025 | 1.811 [1.768, 1.874] | 1.216 [1.168, 1.293] | 1.188 | .771 |
| .00125 | 1.834 [1.781, 1.891] | 1.203 [1.150, 1.240] | 1.059 | .888 |
| .000625 | 1.981 [1.930, 2.025] | 1.076 [1.041, 1.104] | 1.045 | .936 |
| .0003125 | 1.981 [1.939, 2.013] | 1.042 [1.009, 1.080] | 1.032 | .963 |
| .00015625 | 1.975 [1.953, 2.016] | 1.025 [.987, 1.058] | 1.014 | .980 |
| .000078125 | 2.013 [1.978, 2.042] | 1.011 [.974, 1.043] | 1.024 | .988 |
| .0000390625 | 1.997 [1.961, 2.025] | 1.016 [.997, 1.044] | 1.022 | .998 |

At .005 the finite mean-flow first crossings are 222.11 and 165.28. Sampled median confirmations are 231.78 and 167.89. The zero/positive time ratio is 1.38, while the asymptotic equivalents alone would give .677, even reversing the comparison. The first-hit versus streak distinction is measurable. At .005, 7/512 and 13/256 paths lost the threshold during their first streak attempt. At the rarest level these counts were 0/512 and 9/256. The final adjacent slopes for first hits agree with those for confirmation to three decimals.

The relative interquartile width (IQR/median) fell from .310 to .185 at zero and .250 to .082 at .1. At .01, 139/512 zero-penalty runs took more than twice $T_0$, while 108/256 positive-penalty paths finished before half $T_{.1}$. At the rarest level all paths in both cells fell between half and twice the respective constants times the predicted power. These are distribution checks at chosen multiples, not universal incidence bounds.

## 4. Where the crossover occurs [num]

For independent logits at $\kappa=K\rho^2$, [THEORY §4](THEORY.md) predicts $\rho^2\eta\tau\to I(K)$. We integrated the existing scalar equation to cumulative coefficient 40, checking $I(0)$ against the closed form. The last two columns give stochastic medians in those scaled units. The two K=0 cells are reused from the main grid.

| K | $I(K)$ | ρ=.000625 | ρ=.0003125 [95%] |
|---:|---:|---:|---:|
| 0 | .004279 | .004472 | .004415 [.004325, .004464] |
| 100 | .004243 | .004431 | .004305 [.004189, .004434] |
| 1,000 | .003952 | .004037 | .003958 [.003857, .004087] |
| 10,000 | .002652 | .002680 | .002702 [.002652, .002740] |
| 100,000 | .001118 | .001100 | .001109 [.001094, .001127] |

The scale $\kappa\asymp\rho^2$ has a large task-dependent multiplier. Even $K=100$ changes the limiting time by under 1%. At $10^4$ the reduction is about 38%. The model prediction is a decreasing scaled curve across K, while for each fixed K the exponent remains two. The approach to exponent one requires holding a positive κ fixed as ρ falls. For the distinct weak sequence $\kappa=10\rho$, the predicted $\rho\sqrt\kappa\,\eta\tau$ constant is .40945. Median divided by that equivalent rises from .496 at .01 to .906 at the smallest ρ. No fitted break point is required.

## 5. Does the same power change survive Adam? [num, outside Theorem 1]

**Only a qualitative difference survives across these controls.** Higher κ reduced the slope over the rare part of this grid. The pair of SGD exponents is a poor quantitative summary of adaptive training in the tested range.

Hold $b_0,\rho,q$, three independent logits, rewards, group sampling, sampled k3, readout and confirmation rule fixed. Parameterize logits by $\log p_0+w$ with $w_0=0$ in all optimizer controls. Adam uses β₁=.9, β₂=.999, bias correction and $10^{-8}$ outside the square root. AdamW uses decoupled decay .01 on **offsets** w, shrinking toward the initial policy. Decaying absolute logits would be another intervention. The Qwen study's AdamW used zero decay, algebraically the Adam column here for the same coordinates. All three are tabular simulations. No adapters, prompt variation or temperature mapping enter. Matching nominal steps does not match displacement sizes.

Use the same seven levels .01 through .00015625 for every row. The fit ranges are the first four, all seven and last four (.00125 through .00015625). At fixed step .015 the exponent estimates are

| Optimizer | κ | First four | All seven | Last four [95%] |
|---|---:|---:|---:|---:|
| SGD | 0 | 1.786 | 1.893 | 1.978 [1.964, 1.990] |
| Adam | 0 | .934 | 1.388 | 1.941 [1.816, 2.045] |
| AdamW | 0 | .930 | 1.393 | 2.018 [1.918, 2.092] |
| SGD | .1 | 1.267 | 1.150 | 1.050 [1.044, 1.056] |
| Adam | .1 | .713 | .669 | .628 [.590, .671] |
| AdamW | .1 | .727 | .720 | .722 [.681, .751] |

The last four zero-penalty adaptive slopes could be mistaken for an inverse square. The **adjacent** Adam slopes are .85, .92, 1.04, 1.31, 2.16, 2.28. For AdamW they are .84, .94, 1.01, 1.25, 1.81, 3.07. Their final intervals are [1.82, 2.71] and [2.70, 3.40]. This substantial curvature rules out interpreting the pooled near-two fit as a stable regime. Positive-penalty adjacent slopes end at .582 [.425, .715] and .705 [.545, .819].

**Step sensitivity.** Last four levels of the same seven-point range, each entry giving zero / .1 slope.

| Within-path step schedule | SGD | Adam | AdamW |
|---|---:|---:|---:|
| Main SGD decreasing schedule | 1.980 / 1.047 | — | — |
| Half main SGD schedule | 1.983 / 1.051 | — | — |
| Fixed .015 | 1.978 / 1.050 | 1.941 / .628 | 2.018 / .722 |
| Fixed .0075 | — | 1.794 / .628 | 2.342 / .677 |
| $.015[\log(100)/\log(1/\rho)]^2$ | 1.963 / 1.055 | 1.725 / .626 | 2.772 / .651 |

The last row supplies the same vanishing step for all methods. SGD is comparatively stable. Neither Adam column supports a universal exponent claim. At the smallest matched probability the last AdamW zero-penalty cell needed up to 30.55 million updates. Its conclusion would be sensitive to treating censored observations as exact times. The study does not derive Adam asymptotics or assign a mechanism to the bending slopes.

## 6. What a neural rarity experiment could test

**Evidence already available.** The [four-seed exploratory sweep](../../audit/narval-sweep.md) already changed initial training rarity while preserving each prompt's competitor probability. The maximum-number experiment also changes the initialization-matched reference at every level, as Theorem 1 requires. From .02 to .005 at κ=.1 the sample median confirmation changed from 331 to 1,900 updates, a factor 5.74 and a two-point log slope of 1.261. At zero, the .02 median was 380.5 and all four .005 runs were censored at 2,400, so the sample ratio exceeds 6.30 and its slope exceeds 1.328. These are exploratory sample descriptions. Neither the censored zero arm nor a four-seed pair of levels identifies an exponent. The [replication](../../audit/narval-replication.md) adds 20 fresh blocks at .005 alone, with 0 versus 17 confirmations. Do not mix those seeds into a paired rarity slope.

The independent-logit deterministic flow at the **training-mean proxy** $b=.06807$ gives times 24.47, 69.75 and 222.11 at .02, .01 and .005 for zero, and 24.08, 63.43 and 165.28 for .1. Across the fourfold rarity change these imply ratios 9.08 and 6.86, effective slopes 1.591 and 1.389, a gap of only .202. The asymptotic pair would instead give ratios 16 and 4 and a slope gap of 1. The finite benchmark has substantial attenuation even before changing optimizer. This is a scale-free comparison with a stylized model. A fixed multiplier on SGD time cannot repair a disagreement of ratios. A mean over heterogeneous prompt probabilities is itself an approximation.

### Suggested affordable test, conditional on funding [design, no new scored forecast]

**Purpose.** Test if the rarity penalty is steeper without KL on this neural task. Testing convergence to powers two and one is unrealistic at this budget. Use a single original maximum-number panel with fresh, independent blocks. Freeze the complete design before starting. This would test the full LoRA/AdamW procedure as a transfer hypothesis.

1. For 12 new seed blocks pair adapter initialization, prompt indices and uniform streams across three training means (.02, .01, .005) and κ in {0,.1}. Keep the same screen, reward, optimizer, step, temperature and held-out panel. Fit one odds multiplier per level using training prompts only. With original odds $o=m/h$, use $f'=f,\ m'=(1-f)co/(1+co),\ h'=(1-f)/(1+co)$ and fixed role shifts thereafter. Recompute the initial reference $q=p'_0$ prompt by prompt, with no B redistribution. Verify the multiplier, actual initial distributions, per-prompt F invariance, and train and held-out means. Use the same deterministic production panel layout across levels.
2. Allow 1,600, 4,000 and 9,600 updates at the respective levels for **both** κ values. These are administrative caps chosen for planning, not converted flow times. Stop a branch on confirmation if only time is needed. Retain every block and first hit, record censoring, exposure and log ratios. At the replication rate of 27.50 A100 slice-hours per 144,000 updates, 364,800 maximum updates cost roughly **70 slice-hours** before extra checks, startup changes or retries. Earlier stopping reduces training cost. The pilot indicates substantial censoring risk even at .005. A cap of 2,400 alone has already failed there. Compare incidence and capped times between κ arms at the same horizon only.
3. For each block compute $p_k=\log_4[\tau_k(.005)/\tau_k(.02)]$ and $D=p_0-p_{.1}$. These are **within-block** effective slopes. They differ from slopes of marginal medians. Use .01 for predeclared adjacent slopes and curvature checks. For an event use the exact time. For a censored cell use the interval $[N+1,\infty]$. Form conservative intervals for D by monotonicity of the four time terms, assigning unbounded endpoints when needed. Never fit a successes-only slope. For strictly infinite times where ratios would be undefined, treat the comparison as unresolved unless the corresponding finite-horizon inequality itself is forced. Report common-horizon incidence and capped contrasts regardless.
4. **Primary falsification rule.** For the directional claim of steeper zero-penalty scaling, require 10 of 12 strictly positive lower bounds on D for support. Ten strictly negative upper bounds contradict it. Otherwise report unresolved. Under independent blocks and a fair-sign null the two-sided tail is $2(66+12+1)/4096=.0386$. Unknown signs count for neither side. With no censoring and a true positive-sign probability of .8 the chance of support is only .558, rising to .889 at .9. These are design calculations, not observed power estimates.
5. For magnitude, report the conservative median interval from the third ordered lower bound and tenth ordered upper bound. With iid blocks it covers a population median with at least 96.1% probability in the finite-time setting. Compare this single interval to the two proposed gap benchmarks .202 and 1. Exclusion falsifies that specific **finite-window transfer** of the benchmark. Inclusion alone is inconclusive. A wide interval spanning both benchmarks or a sharp change in slope at the middle level prevents an exponent claim. Report per-arm slopes and uncertainty as secondary summaries, including sensitivity to the 19 extra streak updates.

**Decision.** This is affordable as a directional screen at the scale of prior research runs. It is weak for distinguishing nearby quantitative laws. The grid where the CPU estimates approach their limits lies much deeper in rarity than the existing neural evidence, and Adam controls already change the finite-range predictions. If the sole goal is a test of the mathematical exponents, use the CPU study. No GPU work was initiated.

## 7. Reproduction

From this directory use the existing project environment and a C++17 compiler.

    ../../.venv/bin/python -B rarity_design.py 6
    ../../.venv/bin/python -B rarity_analysis.py > rarity_check.txt
    ../../.venv/bin/python -B rarity_figure.py

The [design](rarity_design.py) compiles [the CPU simulator](rarity_paths.cpp) in a temporary directory. Its [cell manifest](rarity_cells.csv) gives every mode, cap, count, level, κ, step and stream. Modes 0/1 are accelerated/direct SGD and 2/3 are Adam/AdamW. The [raw path table](rarity_draws.txt) records cell, replicate, first hit, stopped update and confirmation flag. Each path uses mt19937_64 seeded by $2622120000+10000\,\mathrm{stream}+\mathrm{rep}$. Replicate indices start at zero. Pairing is confined to corresponding Adam/AdamW cells. SGD draws are independent. Changing thread count from six to five reproduced all path, cell, summary, slope and text output hashes on this machine. Floating-point libraries can differ across hosts.

[Analysis](rarity_analysis.py) reads only those tables, existing group/flow utilities, the [draft curves](../../manuscript/cpu_curves.csv) and [historical seed summary](../../audit/results/narval-sweep1/seeds.csv). Bootstrap seeds are 390000 plus stream. The analysis aborts if an event is censored. [Plot code](rarity_figure.py) uses the exported summaries. In the tables, zero/pos/weak denote the three main schedules, K2–K5 denote powers of ten, z/p suffixes denote zero/.1, half denotes half the main SGD step, sgd and main denote fixed .015 controls, low denotes fixed .0075 and dec denotes the smaller matched decreasing step. The [review response](RARITY_HANDOFF.md) separates the numerical evidence and manuscript implications.
