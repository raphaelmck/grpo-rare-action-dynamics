# 02 · Measurement framework: identification audit

**Sources.**
- Theory notes: `research/grpo-timing-theory/CONVERSION.md`, `CONVERSION_APPENDIX.md`, `CUMULATIVE.md` and `ESTIMATION.md`.
- Manuscript: §4 (`measurement.tex`) and appendices `estimators.tex` and `diagnostics.tex`.
- Raw data: the measurement archive `measure.tar`, SHA-256 `d9a3046a…`, matching the report.

Scripts:
- `code/measurement_repro.py` and `code/measurement_stats.py`: reproduction;
- `code/attribution_checks.py`: re-analysis;
- `code/momentum_share.py`: synthetic optimizer study.

## Summary of answers

| Question | Answer |
|---|---|
| Is the natural deletion estimator unbiased for its estimand? | **Yes**, for E Σ_t I_t over training randomness, where I_t is the *immediate, one-step* effect. It is not conditionally unbiased given the path. The manuscript says both. |
| Is the realized pathwise decomposition exact? | **Yes, by construction**: Z_t is defined as the residual. Numerically, every full branch reproduces the parent's held-out y bit-for-bit. Because it is a definition, any arithmetic error in X_t moves into Z_t one-for-one. |
| Does optimizer history invalidate particular causal interpretations? | **Yes. This is the central problem.** Under AdamW (β₁ = .9) the one-step fork books only about 10% of each miss reward's first-order effect in X. The other ~90% arrives through the first moment over the next ~20 updates and is booked in "remaining movement" Z. So "the advantage lies mainly in remaining movement" is close to guaranteed whatever the role of miss rewards. |
| Does the sustained-deletion nonidentification counterexample hold? | **Yes**: c₁ = −.57934 and the contrast is ≈ −56·.927⁶·.068·.005 ≈ −.0121. The delayed-Adam example also holds, apart from an arithmetic slip that changes nothing (see ledger). |
| Interpretation of the neural projection quantities | R is a fixed-metric geometric ratio of gradient products. It is robust to BF16 but is not a response to miss rewards under the actual optimizer. Q is unstable: its local denominator interval spans zero. |
| Why the observed coefficients do not match the shared theorem | λ > ½ in most states, there is no common competitor direction, the metric moves, and a source-to-panel projection is not the theorem's two-source Gram matrix. In addition, the A−B y-gap co-moves with the x-gap at the reference-fork ratio (below). |
| Is the effective-reinforcement identity a mathematical contribution, a measurement definition, or both? | **Mainly a measurement definition.** E_tΔL = I_t + B_t is add-and-subtract. "I_t = π_t E[X \| mixed]" holds because X = 0 outside mixed groups, and the martingale property is standard. Close precedents for the realized-path additive accounting and the one-step influence form exist: In-Run Data Shapley, TracIn, Ren & Sutherland; see `05-novelty-matrix.md`. The estimand is a reasonable design choice. It is not a theorem that should carry novelty weight. |

---

## 1. What the natural estimator estimates

Fix a readout L, for example the held-out mean of y = log(m/h). At update t, the parent takes the actual AdamW step with gradient g, and the deletion branch takes a step with g⁻ = g − r_M b_i. Both branches start from the same parameters and moments. Define

- X_t = L(after step with g) − L(after step with g⁻), and
- Z_t = L(after step with g⁻) − L_{t−1}.

Then L_600 − L_0 = Σ X_t + Σ Z_t identically.

E_t X_t = I_t and X_t vanishes off mixed-miss groups, so Σ(X_t − I_t) is a martingale. The natural estimator Σ X_t over the 693 realized mixed groups is therefore unbiased for E Σ I_t, with variance E Σ v_t^X (`estimators.tex`, V). Paired arm differences inherit this. My reproduction confirms all of the following in the archive:
- the pairing: shared uniforms and shared prompt indices across all four cells;
- r_M = 0 in every deletion branch;
- identical sampled KL in both branches;
- exact parent reproduction.

**But I_t is the immediate effect of the current gradient through the current step only.** AdamW's first moment is m_t = β₁m_{t−1} + (1−β₁)g_t, and its bias-corrected step uses m_t/(1−β₁^t).

- **The fork's share.** The current gradient enters this step's direction with weight q_t = (1−β₁)/(1−β₁^t). This is ≈ .1 for t ≳ 30 and 1 at t = 1.
- **The total.** Over this step and all later steps, the same gradient receives total weight S_t = Σ_k (1−β₁)β₁^k/(1−β₁^{t+k}).

S_t/q_t = 6.40 at t = 5, 9.98 at t = 50, and 10.00 at t ≥ 200 (`results/attribution_checks.txt`). With a slowly varying denominator, step direction and readout gradient over the ~20-step momentum window, the *first-order* contribution of one miss reward to the horizon readout is therefore ≈ (S_t/q_t)·X_t ≈ 10·X_t, plus state-feedback terms. The fork books about one tenth of this in X and the rest in Z.

The manuscript says that remaining movement "can include effects of earlier rewards" and that "prior optimizer state" is part of it. It never says that **by construction the immediate share is about 10% of the first-order effect.** Without that factor, a reader takes the 20/20 and 17/20 block comparisons of Z against X as evidence about mechanism. They are mostly a property of the optimizer.

### Synthetic confirmation [num]

`code/momentum_share.py` uses a shared-parameter model: D = 40 features and 48 train and 48 held-out prompts, with three-letter softmax, GRPO groups and a k3 penalty. For each optimizer it compares three quantities, all measured on held-out mean y:
- X = the sum of one-step deletion effects, as in the paper;
- P = each single-step deletion propagated to the horizon by forced-tape replay;
- S = sustained deletion on the same tape.

| Optimizer | X/P (share seen by the one-step fork) | S/X |
|---|---|---|
| Adam, lr 1e−3 | .117 | 10.55 |
| Adam, lr 3e−3 | .165 | 7.69 |
| SGD, lr .02 | 1.04 | .95 |
| SGD, lr .005 | 1.01 | .99 |

Under SGD the one-step fork captures essentially the whole propagated effect. Under Adam it captures 12–17%. This matches the analytic factor q_t/S_t ≈ .1 to within the expected state-feedback corrections.

## 2. Re-analysis of the 600-update study with the momentum factor [num]

`code/attribution_checks.py` uses the 480 randomized states: one uniformly chosen update per 100-update stratum, shared across cells. At each state the archive stores the first-order (linear) response of the held-out panel for all 45 count vectors. I took the miss-deletion difference, lin[full] − lin[minus M], weighted by the count probabilities over the mixed-miss counts. This gives a precise first-order estimate of the conditional immediate effect. I then multiplied it by S_t/q_t. The stratified sum ×100 estimates the cumulative effect over 600 updates.

| A − B, held-out mean y | Number | Copy |
|---|---|---|
| First-order conditional immediate effect (this re-analysis) | **+.046 [+.036, +.058]** | **+.021 [+.002, +.038]** |
| Forward-difference conditional immediate effect (paper, canonical) | +.042 [−.036, +.113] | −.001 [−.063, .056] |
| Forward-difference realized immediate effect (paper's headline) | −.020 [−.102, .054] | −.007 [−.061, .050] |
| Momentum-complete first-order effect, ×S_t/q_t | **+.476 [+.364, +.603]** | **+.223 [+.058, +.376]** |
| Observed A − B Δy | +.983 [.778, 1.198] | +.538 [.323, .829] |
| Momentum-complete share of observed gap | **.49 [.36, .65]** | **.41 [.12, .79]** |

Intervals use 100,000 whole-block resamples with seed 990002.

Two separate findings follow.

**(a) The headline "no resolved increase in the immediate contribution" depends on the estimator.**
- The first-order estimate of the *same conditional estimand* resolves a positive A − B immediate effect on both tasks. Its mean (+.046) agrees with the paper's canonical forward estimate (+.042), but its interval is about 7 times narrower.
- The forward correction u = x − a adds noise, and the noise is arithmetic. In the paper's own FP32 replay at two unscored states, the held-out pure contrast evaluated in FP32 was .02345 and .00634. The first-order derivative was .02337 and .00633, within 0.4%. The production BF16 forward pass gave .06479 and .00984, off by factors of 2.8 and 1.55 (from `audit/results/narval-measure1/dry/precision-{0,2}.json`, fields `fp32_chunk`, `fp32_grad` and `bf16_full`).
- At these step sizes the first-order projection is the accurate estimator of the immediate effect. The production forward difference is noise-dominated: across 60 A states per task, rebatching moves the pure contrast by .024–.026 on average and reverses its sign in 16/60 and 23/60 states.
- The *realized* estimator (−.020) also carries legitimate martingale noise from which groups happened to occur. That noise is real, but it makes the realized estimator the least informative of the three about E Σ I.

**(b) Under the momentum factor, miss reinforcement can account for roughly half of the early A − B log-odds advantage.**
- The momentum-complete first-order attribution is +.48 (number) and +.22 (copy), about 49% and 41% of the observed gaps.
- Both intervals exclude zero.
- On these estimates, the manuscript's sentence "The advantage lies mainly in the movement that remains after this deletion" is uninformative about mechanism: the remaining movement contains most of the miss reward's own first-order effect.

**Assumptions of (b).**
1. The readout gradient ℓ, the step direction P and the Adam denominator are roughly constant over the ~20-step momentum window.
2. Second-moment effects of deleting r_M b are ignored. Deleting it slightly lowers v and so enlarges later steps, a second-order effect of opposite sign.
3. State feedback is ignored: changed m alters future sampling, and both the synthetic P/X > 10 and S/X > 10 show this feedback can be positive.
4. Six randomized times per run. The stratified estimator is unbiased for the canonical count target given the path, but it is coarse.

This is a *sensitivity analysis showing non-identification of the paper's attribution*, not a replacement point estimate. The safe statement is: **the 600-update study cannot apportion the A − B advantage between miss reinforcement and other forces. The one-step decomposition is structurally biased toward "remaining movement" by a factor of about 10 under AdamW.**

## 3. An alternative reading: co-movement with the competitor gap [num]

The A − B gap in held-out y moves almost in lockstep with the A − B gap in held-out x = log(f/h):

| | Fresh, number | Fresh, copy | Historical, number | Historical, copy |
|---|---|---|---|---|
| A−B Δy / A−B Δx | .822 [.789, .859] | .890 [.859, .913] | .792 | .879 |
| Per-block correlation of the y-gap with the x-gap | .980 | .999 | — | — |
| Reference-fork y/x ratio at A states (7H/1F reference change) | .860 [.695, 1.385] | .876 [−.72, 2.55] | — | — |
| A−B (Δy − fork ratio·Δx) | −.045 [−.086, −.001] | +.009 [−.008, +.029] | — | — |

The historical values are at update 600 and come from `code/historical_y600.py`.

The y and x log-odds share the denominator h. Arm B moves 90% of the competitor's reference mass to H, so the KL term pulls h up and therefore pushes x and y down together. Once the competitor channel is removed at the fork's own y/x response ratio, the y-gap leaves essentially nothing on either task. This is consistent with an account in which **the reference change acts on y mainly through the shared H direction**: the aligned route of Theorem 3, at slopes above its λ ≤ ½ hypothesis.

Sections 2 and 3 are not contradictory: miss rewards also move x through aₓᵀPb, and the fork ratio is itself a mixture. Together they show that the measurement design does not identify how the early advantage divides between (i) miss reinforcement, momentum-carried, (ii) shared-H / competitor restoration and (iii) KL on M. The manuscript should say exactly this, not describe the advantage as lying "mainly in remaining movement".

## 4. What cannot be inferred, explicitly requested

From the 600-update study one **cannot** infer:
1. That **previous miss rewards** contributed little. About 90% of each reward's first-order effect is booked in Z by design, and later state feedback adds more.
2. Anything about **competitor gradients** as a cause of the advantage. Remaining movement pools competitor reward, KL on all roles, momentum from past miss rewards and v-denominator history. The fixed-order decomposition (carryover / KL / flag) was too noisy (`narval-measurement.md`, e.g. flag contrast [−1.105, −.118] on number but [−.425, .269] on copy).
3. Anything about **optimizer memory** as a separate mechanism. The design has no stop-momentum or moment-reset arm, and the paper rightly avoids such a claim. But the one-step/remaining split is not neutral with respect to optimizer memory; it is confounded with it.
4. The **sustained-deletion** effect. The two-world construction in CUMULATIVE shows that one-step forks cannot identify it, and the continuation identity gives the missing term.
5. Anything about **establishment**. No run established by update 600: the maximum mean m was .006.

## 5. Neural projection quantities

- **R** is the pooled held-out projection of the P\*-orthogonal residual e_i = b_i − λ_i a_i over its local norm. P\* is the inverse Adam denominator at zero current input. R = .694 (number) and .283 (copy), robust to BF16 because it is built from gradient products.
  - It is a statement about gradient *geometry* at 60 A states.
  - It ignores momentum, moving denominators and the aligned component. The aligned component offsets most of the residual gap: +14,937 residual against −11,374 aligned, leaving a full number − copy gap of 3,563 [−3,732, 10,358].
  - "Projected transfer passed" is therefore a pass on a quantity the paper itself shows to be incomplete.
- **Q** (substitution held-out / local) is unidentified on number: the local denominator interval [−.0069, .0622] includes zero, and 6,172–6,238 of 100,000 bootstrap denominators are negative. Treat it as uninformative, not as a failure of the mechanism.
- **Reference test and adaptive-term test.** The adaptive-term forecast (current plus momentum magnitude above the forward residual) failed by −.0206. Because the forward residual is BF16-noise-dominated (§2a), this "failure" partly measures arithmetic noise. The manuscript says forward residuals "can contain substantial arithmetic sensitivity"; it should draw the consequence for this test.
- **Norm and pure tests** narrowly missed their cutoffs. As frozen tests they stand. The pure-test margin interval [−.0078, .0075] is centered at zero, so neither direction is supported.

## 6. Recommendations for the measurement section

1. Insert the momentum factor wherever the immediate/remaining split appears: state q_t ≈ .1 and S_t/q_t ≈ 10.
2. Replace "The advantage lies mainly in the movement that remains" with a non-identification statement. Report the first-order conditional estimate (+.046 [.036, .058] and +.021 [.002, .038]) alongside the forward ones, and say which is numerically reliable.
3. Remove or reframe the 20/20 and 17/20 block-count comparisons of Z against X. They mostly reflect the optimizer's factor of about 10.
4. If an attribution claim is wanted, run a **forced-tape propagated deletion**: replay the parent's uniforms and prompts with a single reward deleted and the momentum carried forward, which gives P in the synthetic study. Or run a **stop-gradient-into-moments** variant, where the miss term is applied to the current step but excluded from m and v. Both are CPU-cheap on the synthetic model and GPU-moderate on the neural one.
5. Compute the first-order (projected) realized X_t for the 693 natural forks. The gradients are reconstructable, so this needs no GPU training, only backward passes at archived states. This removes BF16 forward noise from the headline realized estimate.
