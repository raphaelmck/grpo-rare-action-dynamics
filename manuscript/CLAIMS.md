# Claim ledger for the tied-reward paper

Read with the [paper](main.pdf), [source register](evidence/README.md) and previous ledger (external record). Labels identify evidence type. A proof or successful prospective prediction is not a claim of priority.

## Defensible central claim [num]

For this frozen Qwen3-1.7B letter policy, panel, group size, coupling and training budget, assigning more sampled-k3 reference mass to a rejected inversion preserved a sorted omission relative to correctness. Both accepted answers earned zero. The result survives preserving their reference odds on every display. The treatment changes the entire reference at fixed initial sampling probabilities and fixed coefficient. It estimates the contrast between policies trained under two allocation rules.

| Contrast | Predeclared test at 300 | Mean paired change in Y [pointwise 95%] | Absolute change in M, pp |
|---|---|---|---|
| A0 minus B0 | 25 wins, 5 losses, 0 ties. Two-sided p .000325. Pass | +.928 [.613, 1.230] | +.0198 [.0111, .0285] |
| A0 minus P0 | Gate opened. 27 wins, 3 losses, 0 ties. Two-sided p .00000843. Pass | +.845 [.560, 1.142] | +.0195 [.0120, .0277] |

Only these signs were confirmatory. Each comparison uses the same 30 blocks and A0 runs. Y averages log M/H within displays. P moves freed mass proportionally to H and M, increasing M reference mass from .9515% to .9820% on training displays. B holds M mass fixed while reducing its relative odds. The sign tests concern matched signs. Pointwise block intervals describe effect magnitudes conditional on these panels. Task, direction and time were informed by earlier results, without independent registration.

## What else the data support [num]

* **Preservation.** Screened M fell from .8840% to .0405%, .0207% and .0210% under A0, B0 and P0. Mean F also fell. A0 minus P0 at 600 was +1.298 [1.002, 1.600] with 29 positive pairs. Log widening +.453 [.106, .816] coexists with uncertain absolute widening +.00936 [−.00141, .02085] pp. At 600 the absolute gap is .0289 pp. Neither reference switched.
* **Specificity.** At 300 A0 minus P0 in log M/F was −.064 [−.096, −.033]. A0 minus B0 was −.070 [−.106, −.031]. M loses relative share versus the controls, although its share in A0 rises from its own baseline. This is compatible with broad preservation of errors. Of 126 A0 omission draws, 22 earned positive standardized advantage. There is no claim of zero reinforcement.
* **Preferential learning.** Adding a bonus at fixed A or B raised log M/F on the screen by .050 and .060. On unfiltered items the signs reversed. No P+ was run. The bonus-by-reference contrast on Y was +.102 [−.238, .463]. No equivalence conclusion follows.
* **Practical scope.** A0 minus P0 on the unfiltered letter panel was +.554 in Y but −.236 [−.667, .162] pp in mean M. Across all six orders the mean log effect was +.706. Shared prompts and policies preclude counting panels as independent studies.
* **Exploratory generation.** The new split's planned unseen comparison was −.116 [−.185, −.050] in Y and −.351 pp, 11 positive, 19 negative, p .20049. A negative mean and inconclusive sign test coexist. Tokens, error class, projection, optimizer, panel and horizon all differ. Six projections share streams. This is a generalization warning.
* **Later exploitation remains open.** No neutral crossing by 600. A+ and B+ each confirmed 3/30 in disjoint blocks. Fixed-sampler calculations concern opportunity alone. The [v3 plan](../audit/code/trillium/sort5a-factorial/release/AMENDMENT.md) tests differential bonus response I before growth gap D. The five-point benchmark belongs only to mean raw R. Neither result has been observed here.

## Mechanism and limits

* **[lit]** The expected detached sampled k3 ascent gradient corresponds to minus KL(reference ‖ policy). See Tang and Munos v1 Eq. 3 and Vojnović and Yun v3 Eq. 10. Source notes (external record) also cover interference, position bias, attribution and softmax timing.
* **[proof]** Conditional on inversion count, the neutral expected reward coefficient on the within-accepted log odds is zero. At a shared state A minus P changes the expected ascent direction by κd times ∇u + (c−c₀)∇y. The conditional target is unchanged, its weight changes. See §4 and [Appendix A](proofs.tex).
* **[proof]** At each fixed positive flow time and sufficiently small conditional omission prevalence, the fixed positive cross-gradient model gives yP below yA below start. The limit at fixed prevalence and infinite time returns both to the same conditional target. This statement concerns one prompt and expected gradient flow.
* **[num]** On A0 histories the common-state conditional coefficient difference sums to −.00749 in expectation while the pooled difference is positive. Coefficients do not measure delivered changes. An orthogonal-coordinate Adam example also yields an effect. No measured neural mediation or channel share.
* **[num]** Historical rare-winner scaling and reference ordering remain in Appendix C as context for strict bonuses. Full former arguments are preserved in the previous version (external record). They are not invoked for neutral rewards.

## Frozen history [num]

| Program | Outcome retained |
|---|---|
| Earlier coefficient and omission studies | Number supported stronger KL and full versus omission. Copy full versus omission failed with 2 versus 0 and p .50. |
| Maximum number allocation | Exposure plus timing passed. Matched-product comparison passed. One-step ratio .820 failed the .800 upper bound. |
| Copy allocation | Exposure component passed. Joint timing failed with only 69.45 updates saved. Matched-product time failed. One-step ratio .908 failed. |
| Fresh diagnostic blocks | R passed. Q, optimizer split, local magnitude and pure held-out response failed. Last two were exploratory forecasts. BF16 decisions stand. FP32 Q ratio .676 would pass. |
| Earlier sorting with bonus | Direction failed at 16/13/1, p .711. Mean 179.5 failed the 200 threshold. Original conjunction failed. Exposure failed because 21 wins accompanied a negative mean. Six discordant confirmations favoring A cannot change these scores. |
| Five-arm neutral comparison | Two ordered sign tests passed. No establishment or interaction score was added. |
| Digit study | Exploratory planned direction unresolved. Mean opposite to letter choice. |

The historical total 3/11 counts only the number, copy and fresh diagnostic rows. It excludes other programs. Number and copy allocation cohorts were independent across tasks. Diagnostics used matched blocks. Reconciled immediate FP32 effects +.0392 and +.0164 coexist with first-order +.046 and +.021 and realized production −.020 and −.007. The residual contains delayed optimizer history. The 49% and 41% calculations extrapolate moments and cannot identify causal shares. See [reconciliation](../audit/narval-replay-reconciliation.md) and audit response (external record).
