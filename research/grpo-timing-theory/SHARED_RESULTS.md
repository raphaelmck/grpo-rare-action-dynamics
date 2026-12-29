# Numerical checks and placement in a submission

21 December 2026 · All tables are [num]. They use CPU simulations and the already reported starting probabilities of the [maximum-number task](../../audit/narval-onpolicy.md) and the [original copy omission study](../../audit/narval-transfer.md). No ongoing copy-anchor data, code, logs or protocol informed this work. The [prediction record](SHARED_PREDICTIONS.md) was created separately before the validation suite. It states its information set.

## Main-text placement

1. Use [Theorem 1](SHARED.md) to distinguish moving reference mass from starting with a different policy. Report the strict direction and the elasticity bounds. The numerical elasticities below illustrate why a reference effect can attenuate.
2. Lead the transfer discussion with Theorem 2, the exact decomposition Δy_j=λ_jΔX+ηK_ji g_M, and the symmetric reduction. Include the finite-rarity balanced-allocation identity as a falsification test of the shared competitor assumption. Use one reversal example, explicitly marked as a counterfactual model.
3. Retain equation (2) as a local measurement identity alongside the previously reported [AdamW ratio miss](../../audit/narval-anchor.md). Do not describe it as validating the timing theorem on a transformer.
4. Put derivative formulas, extreme-ratio limits, stopping arguments, negative-transfer cases, the full optimizer diagnostic and numerical grids in the [appendix](SHARED_APPENDIX.md). Keep the prospective record separate from all retrospective interpretation.

## Sensitivity in the scalar model

Use A=C=2, B=1, κ=.1, starting f=zρ, m=ρ. The last two columns are local elasticities at s=1. O means omission. The limiting units are ρη times update count.

| z | T at s=1 | T at s=.1 | T under O | ∂log T / ∂log z | −∂log T / ∂log s |
|---:|---:|---:|---:|---:|---:|
| .2 | .22045 | .22086 | .22034 | .0634 | .0021 |
| 4.6004 | .49139 | .52342 | .51539 | .4909 | .0655 |
| 13.614 | .81576 | 1.04964 | 1.06118 | .3855 | .2124 |
| 60 | 1.14060 | 2.34881 | 3.09416 | .1090 | .3910 |

The derivative with respect to z is positive throughout the theorem. Its elasticity need not grow with z. At z=.2 full restoration takes longer than omission while increasing s still accelerates establishment. At the two task ratios the predicted normalized time increase from a tenfold reference reduction is about 6.5% and 28.7%, respectively. These are analytical-model outputs at the known starting ratios. They do not score the original forecasts or give an incidence prediction for a new GPU experiment.

## Two-prompt reversal with identical local gradients up to rotation

Each prompt's own contrast Gram matrix is fixed at (2,1,2). Both prompts have the same initial probabilities within a row. Only the off-diagonal residual overlap c varies at fixed task. All arms have unmodified reference, κ=.1.

| Proxy | c | Limiting time | Sampled mean ± SE at η=.05 | Confirmed by θ=.95, out of 512 |
|---|---:|---:|---:|---:|
| Maximum number | 1 | .81576 | .84293 ± .00573 | 406 |
| Copy | 1 | .49139 | .53391 ± .00392 | 512 |
| Copy | 0 | 1.15980 | 1.17591 ± .00677 | 30 |

The illustrative budget .95 was selected after computing the scalar limits. The finite experiments use initial probabilities (.06807,.005) and (.02314,.00503) for (f,m), respectively. At c=0 the prompts share all competitor movement and part of each miss update. The private directions receive only local miss reinforcement. All 512 paths in each cell confirmed by θ=8. At η=.2 the corresponding counts by .95 are 299, 484 and 128. At η=.0125 they are 495, 512 and 0. This example demonstrates timing rather than permanent prevention.

For comparison at the same number of updates and same learning rate, divide the limits by the respective initial miss probabilities. At c_max=1, the leading times are equal at c_copy≈.329. At c_max=.75 the break-even value is .165. At c_max=.5 it is .0024. Below those values copy takes longer in this family. If c_max is substantially below .5, changing c_copy over [0,1] alone cannot reverse the leading order in this example. These are conditional model thresholds, not estimates for either task. Two latent groups stand in for two prompts. Their overlap parameter does not directly equal an unweighted average over a large neural evaluation panel.

**What would count against this explanation?** If copy has comparable residual transfer, comparable overall local step scale and comparable conditional reinforcement with the actual moments, reducing residual overlap is a poor explanation. Divergence between training and panel responses would instead implicate the evaluation mapping. A reduction only after optimizer normalization points to the adaptive terms. A budgeted incidence difference cannot select among these mechanisms by itself.

## Heterogeneity and computational checks

The heterogeneous sampled example sets z=(13.614,4.6004), r=(1.3,.7), c=.5, λ=(.5,.5), ρ=.005. This synthetic pair uses the original two competitor-to-miss ratios as coefficients of the common scale ρ. Because the r values differ, actual within-prompt starting ratios are z_i/r_i. It does not reproduce either screen.

For z=(13.614,4.6004), r=(1.3,.7), c=.5, λ=(.5,.5), the limiting times for s=(.1,.1), (1,.1), (1,1) are 1.12568, .96530, .92597. Integrated exposures at θ=.2 are .93348, .96706, .97860. Increasing the first reference alone raises exposure on both prompts. Explicit full-field integration for λ=(.3,.5) gives the same scaled crossing 0.70603419 at ρ=.005 for (s₁,s₂)=(.5,.5) and (.6351666700,.1), whose weighted totals agree. In that geometry the limiting value is .68263893.

* [shared_check.py](shared_check.py) · [output](shared_check.txt). Integrates sensitivity equations and checks them against centered parameter differences. Compares the symmetric reduction with direct two-prompt integration, tests ordering on heterogeneous paths, and verifies 100 exact matched AdamW decompositions with a nonlinear statistic and nonzero weight decay. The worst absolute discrepancy was 3.54×10⁻¹⁰, including ill-conditioned first-step subtractions. The stable direct step form is preferable for numerical reconstruction. A separate exact 90-state average (two prompts times 45 groups) checks the balanced-allocation test. The norm of the expected raw contrast is below 10⁻¹⁶ and the frozen-denominator step contrast is below 10⁻¹⁶, while the expected Adam step contrast has norm 4.91×10⁻⁸. This constructed moment state illustrates noncancellation, without quantifying a typical neural effect.
* [shared_validation.py](shared_validation.py) · [output](shared_validation.txt). Constructs explicit affine features, integrates the finite 45-count expected gradient, and independently integrates the rare limit using total reinforcement as the clock. Across 16 settings at ρ=10⁻⁶ the largest relative discrepancy was below .004%. Tests compare truncation at reinforcement 65 and 100. The finite-field integration uses the mean probability hitting .10.
* [shared_paths.cpp](shared_paths.cpp) · [output](shared_paths.txt). The sampled implementation draws an independent prompt and eight fresh uniforms per update. The endpoint uses 20 post-update panel means. The output reports a scaled time horizon of eight and integrated early exposure through θ=.1 or confirmation, whichever comes first, rounded to an update. Seeds 853123 through 853634 are reused across conditions. Each SE is the marginal sample standard deviation divided by √512. Tests use fixed finite ρ and illustrate the stochastic law. They do not prove the double limit.

## Reproduction

From this directory, using the existing CPU environment,

```sh
../../.venv/bin/python -B shared_check.py > shared_check.txt
../../.venv/bin/python -B shared_validation.py > shared_validation.txt
c++ -O3 -std=c++17 -Wall -Wextra shared_paths.cpp -o /tmp/shared_grpo_paths
/tmp/shared_grpo_paths > shared_paths.txt
```
