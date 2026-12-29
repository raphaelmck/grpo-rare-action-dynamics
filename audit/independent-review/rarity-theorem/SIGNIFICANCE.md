# Significance and publication assessment

## Attacking the practical claim

**Is λ just a rescaling?** No. Scaling the metric changes time and leaves λ fixed. But λ belongs to the parameterization and optimizer, not to the task: natural gradient removes it, and splitting an action changes it.

**Does a standard deterministic argument give the exponent?** Yes, in a few lines ([PROOF_AUDIT](PROOF_AUDIT.md)).

**What does the stochastic proof add?** It rules out noise changing the scale, uniformly in ρ, and allows a fixed step at κ=0. That is real work with standard tools. Sampling does not change the exponent below λ=1, so a reader will see the proof as confirming the flow. The stochastic effects become essential at λ≥1, which the theorem excludes.

**How restrictive is positive coupling?** B>0 is mainly a proof device. The binding restriction is λ<1, together with one competitor.

**Perturbations.** The exponent survives reward noise (SD .3 and 1), raw advantages and G=2. It changes with the number of competitors, with large normalized groups and with the metric. At ρ=.005, moving λ from .5 to .6 doubles the time, so errors in λ matter as much as rarity itself.

**Accessible rarity.** The asymptotics are not informative there. The flow slopes from ρ=.02 to .0025 are 1.51, 1.67, 1.81 at κ=0 and 1.40, 1.38, 1.27 at κ=.1. At ρ=.005 the asymptotic constants rank the two arms the wrong way round.

**Neural evidence.** None separates geometry from initial probability. The project's own shared-gradient check failed its premise: measured slopes exceeded .5 in 32 and 53 of 60 states.

**Fatal limitation for an expert reviewer.** The exponent is a function of an exogenous, constant λ in a one-competitor bandit under plain SGD. In a network λ is unmeasured, drifts, and involves many competitors and an adaptive optimizer. Without evidence that a measured λ predicts timing, the law explains only its own model.

## Assessment of the three papers

Scores are my guess at an ICML-style reading, not a prediction of actual reviews.

### 1. The existing theorem, standalone

| | |
|---|---|
| Strongest contribution | A uniform in-probability rarity law with a KL crossover in a sampled three-action model |
| Closest work | Solovev 2026; Lin et al. 2505.03155v2; Li et al. 2102.11270v3 |
| Weakest assumption | One competitor with fixed λ |
| Likely objections | "Elementary exponent"; "inverse square is an artifact of three arms"; "no evidence beyond a toy bandit"; "Adam does not follow it" |
| Minimum addition | Many competitors, the λ≥1 regime, and a neural test. That is paper 2. |
| Correctness / originality / significance / empirical | Strong / fair / weak / weak |
| Outcome | **Reject.** Possibly a workshop paper. |
| Invest? | **No** |

### 2. Generalized emergence law with controlled neural validation

| | |
|---|---|
| Strongest contribution | Time to emergence set by integrated suppression, with polynomial, exponential and failure regimes, and exponent n+1 for n independent competitors |
| Closest work | Solovev 2026 (same geometry, same threshold, infinite moments at the boundary). Sun and Agrawal unread. |
| Weakest assumption | Suppression follows a fixed profile H(u); several losers must share one reward |
| Likely objections | Overlap with the December preprints; "n+1 depends on how actions are labeled"; neural test built to satisfy the theory |
| Minimum addition | Measured geometry predicting timing on natural gradients, out of sample, better than initial probability alone |
| Correctness / originality / significance / empirical | Not fully audited / fair to good / fair, good with neural evidence / none yet |
| Outcome | **Borderline** with a positive natural-geometry result, **weak reject** without |
| Invest? | **Yes, but gated** (below) |

*Post-verdict notes on `generality/`.* I read it after freezing the initial verdict and did not audit its proofs in full.

- Its n+1 law and variational λ=Bᵀw match my separate derivation.
- Its critical-slope limit law agrees with my own code: at ρ=10⁻³ the means are .134 and .148 against limits .141 and .158, still rising, and the SDs match within 5% ([results/c8.txt](results/c8.txt)).
- Its proof needs losers with equal reward. My runs with unequal rewards still show n+1, so that restriction looks technical.
- Its assessment lists margin asymptotics and the boundary regime as open novelty checks. **Solovev now covers part of both.** What I did not find elsewhere: the rarity exponents, the integral criterion and the critical limit distribution.
- Its proposed neural test fixes λ with a constructed preconditioner on one prompt. A pass would show that a small network stays close to its linearization. It would not show that natural training has a predictive λ. Its "natural-geometry follow-up" is the test that matters.

### 3. Reference-allocation paper, rarity theorem as support

| | |
|---|---|
| Strongest contribution | The paired experiment: at a fixed initial policy, changing only the reference changes a reward-tied error (25/30 and 27/30 pairs) |
| Closest work | Huang et al. 2611.14467v1 on reference resets; the KL-regularized RL sources in the literature map |
| Weakest assumption | One model size and mainly one constrained task |
| Likely objections | Generality across tasks; what mechanism links the reference to the outcome. The rarity theorem does not answer either. |
| Minimum addition | A second natural task or model. No more rarity theory. |
| Correctness / originality / significance / empirical | Not re-audited here / good / fair to good / the strongest of the three |
| Outcome | **Borderline**, and the best use of effort |
| Invest? | **Yes, first** |

The rarity theorem needs a strict reward advantage. The headline sorting task is a tie, so the theorem does not explain it. The supplement already says so. Keep it there, change "independent-logit" to "three-action, independent-logit", and cite Lin et al., Li et al. and Solovev.

## Gate for further investment in paper 2

Stop at the first failure.

1. **Read Sun and Agrawal.** If either proves a rarity or first-passage law with this geometry, reduce paper 2 to an application.
2. **Measure λ on natural gradients**, for example over the 64 archived prompts, with all relevant competitors. If its spread is negligible or its drift during suppression is as large as its spread, stop.
3. **Predict before training.** Using plain SGD, forecast per-prompt times from the measured geometry, and compare the errors with a baseline that uses initial probability only. If geometry does not clearly win out of sample, stop.
4. **Repeat with Adam.** If the advantage vanishes, the result remains a theory paper about SGD and should be pitched that way.
