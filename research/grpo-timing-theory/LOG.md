# Research log · 2026-12-20

[Proofs](THEORY.md) · [Prospective GPU tests](PREDICTIONS.md) · [Flow](flow.txt) · [Sampled trajectories](paths.txt) · [Checks](check.txt)

## Initial assessment and prior-art check

Read workspace and project instructions, literature map, addenda, and relevant report sections (status, timing, gradients, stationarity, optimizer and naming). Reviewed Narval replication, sweep, pilot and calibration, timing transfer, probe-miss pilot, the binary equilibrium note and the relevant implementations under audit/code (paired_miss_pilot, timing_transfer, verify_binary_grpo, narval/pilot and calibrate). Replication uses single on-policy groups, fixed label shifts, one optimizer step, sample SD and no advantage gradient. The panel mean is held out. LoRA uses AdamW at 1e−5 with zero decay. The archive reports predictable exposure on the scheduled training prompt. No fresh GPU evidence was sought.

[lit] Overlap from the verified workspace survey and addenda, with locations:

* Tang & Munos 2506.09477v1 Eqs. 3–4 and Vojnović & Yun 2502.18548v3 Eqs. 10–11 give the expected gradients and k3 stationarity. Davis & Recht 2510.13651v1 Eqs. 3.4, 4.2 and §6 and Singh et al. 2611.13560v1 App. L.1 Prop. 4 Eq. 6 cover the binary finite-group reward reduction. The project binary note Theorem 1 supplies the limiting two-action root. Three distinct rewards do not admit the same scalar reduction directly.
* Lochab, Li & Zhang 2605.00365v1 Cor. 4.1 and App. A.2 address sampling and waiting. Hochberg 2611.37511v2 SI Result 6 and S3 discuss slow takeoff and optimizer-dependent rarity scaling. [num] The S3 plain ascent numbers already suggest nearly quadratic delays. Mei et al., NeurIPS 2020, *Escaping the Gravitational Pull of Softmax*, Thm. 1 gives a corner escape lower bound. Cesani et al. 2603.15001v2 §§4,6 and Mei & Osband 2605.11908v1 Thms. 1–2,6 bear directly on regularization, escape and geometry.
* [lit] Chung et al. 2008.13773v3 Prop. 1 and discussion, Mei et al. 2402.17235v1 App. A Eqs. 209–210 and Wilson et al. DOI 10.1534/genetics.116.191478 Eq. 4 bear on adaptive survival, exposure and establishment. [num] Garg (2026) Figs. 2–3 measures discovery and amplification at fixed KL. Balles & Hennig (ICML 2018) §1.1 Eqs. 8–9 analyzes Adam's moment ratio.
* The audit itself already identifies unsampled action effects, flag cancellation, and optimizer sign reversals. The mathematical target here is the stochastic timing law with an explicit geometry exponent, not priority for those mechanisms. This uses existing mapped sources. No new paper or novelty claim. A broader independent priority search remains open.

## Strategies and decisions

1. A stationary-point argument cannot determine a 20-step hitting time. A first-appearance model alone fails against the matched replication. A constant success probability per miss ignores changes to both odds and future gradients. A naive approximation β≈the lone miss advantage ignores dilution by simultaneous flags.
2. [proof] In a constant contrast Gram matrix, eliminating the flag coordinate gives an exact identity. It exposes the suppression exponent. Accumulating expected gradients at the current state is not a stochastic path comparison. The proof uses stopped conditional drift and variance, then uses integrated miss probability as a clock. At zero KL, accumulated positive miss reinforcement is monotone. Under k3 it is not, so a lower excursion bound is needed. A uniform global variance bound on sampled k3 fails as p approaches zero.
3. [proof] The critical scale is κ comparable to ρ^γ. In the transition window the rescaled competitor variable has a scalar equation in cumulative reinforcement. Above it the fast flag probability tracks the binary root. For tabular logits a way to understand the exponent is that competitor odds fall roughly as inverse time during early suppression and miss odds inherit the square root. Integrated miss opportunities then grow roughly as ρ√t. The k3 floor changes this to order ρ√κ t after relaxation. The formula includes a separate direct κρ contribution. A floor on f in the proof is probabilistic, not an invariant of every sampled path.
4. [proof] Contradictions to a universal acceleration claim include neutral binary flow, excessive κ, zero or negative cross-products and identical error features. The k2 proof needs a different rectangle since its restoring coefficient grows logarithmically. A fixed Adam metric is inadequate even for a one-step intervention. A derivative of one normalized coordinate can change sign.
5. Prospective forecasts recorded locally in PREDICTIONS.md (SHA-256 99cd6b0ad4766310cc56f5661326ab03909cfc02b665bf8de422d952e141744f). The anchor-only and common-state tests separate the mean flag-restoration account from aggregate KL strength and instantaneous optimizer geometry. No results for these GPU interventions used, no message sent to another thread.

## Numerical work [num]

The proxy collapses training prompts to one distribution with b=.06807 (rounded screen mean), ρ varied. This loses heterogeneity and train/evaluation differences. It is deliberately uncalibrated to GPU time. Flow uses 45 count states and LSODA. The sampled code uses 1,024 matched MT19937 seeds per cell, miss first in the categorical partition (different uniform coupling from Narval, identical marginal law), stops at confirmation, and averages pre-step draws through min(600, confirmation). Mode 0 is k3 SGD, mode 1 k2 SGD, modes 2 and 3 k3 Adam with offsets 1e−8 and 1e−4. Quantiles are order statistics with budget+1 representing censoring. The SGD and Adam learning rates are different. These are checks of examples, not independent replications.

| ρ | κ | SGD discoveries / 1024 | Confirmations by 6000 | Median confirmation |
|---:|---:|---:|---:|---:|
| .005 | 0 | 1024 | 1024 | 1209 |
| .005 | .1 | 1024 | 1024 | 872 |
| .0025 | 0 | 1024 | 793 | 4153 |
| .0025 | .1 | 1024 | 1024 | 2083 |
| .00125 | 0 | 1022 | 20 | >6000 |
| .00125 | .001 | 1022 | 23 | >6000 |
| .00125 | .1 | 1024 | 890 | 4522 |

At .005, SGD step .2 and horizon 2400, zero KL reached 968/1024 (the κ=0 mode 1 control). Tabular Adam step .015 reached 1024/1024 for both 0 and .1 at default ε. This proxy does **not** reproduce the Qwen location or size of the effect. At .005 the first mean-flow crossing times are 222.11, 221.10 and 165.28 for k3 coefficients 0, .001 and .1. At .1 the asymptote alone would give 252.92, illustrating the error from treating .005 as arbitrarily rare. K2 at .1 gives 201.08. The k2 asymptotic obstruction can be far outside this range.

Independent ordered-draw enumeration checks both expected gradients to absolute tolerance 1e−13. The limiting integral at k=0 matches the beta expression. At ρ=.00001953125 scaled flow times in all six critical-window checks are within .14% of (3), and the two fixed-κ checks are within .36% of §5. These compare deterministic equations. They do not validate the stochastic proof or a LoRA approximation.

## Open assumptions and failure tests

* Fixed positive κ at fixed nonvanishing step size and arbitrarily long budgets is outside the localization guarantee. The theorems do not give a limiting incidence at exactly the transition time, a central limit law, or practically tight constants in (2).
* Unknown Qwen cross-prompt gradients, optimizer history and curvature could dominate. A panel-mean log ratio is different from a log ratio of panel means. Prompt selection, position biases, reward dilution and differing miss quality could all change establishment at equal total exposure. Measure the forecasted contrasts before interpreting counts causally.
* Fixed positive κ in the theorem starts from its own reference. The anchor-only forecasts use a modified reference in the finite flow calculation. Their transport to GPU, including numerical cutoffs, is a hypothesis. No GPU rates or seed outcomes were fitted.
* The transition law is for fixed finite G=8 and fixed gaps. Replacing it by population normalization removes the bounded rare-outlier advantage. Any extension to growing group size needs a separate uniform argument.

## Reproduce from this directory

```sh
../../.venv/bin/python flow.py > flow.txt
../../.venv/bin/python check.py > check.txt
c++ -std=c++17 -O3 paths.cpp -o /tmp/grpo_paths
/tmp/grpo_paths > paths.txt
```

## 2026-12-21 · Distinct initial policy and reference

Read the [anchor](../../audit/narval-anchor.md), [copy](../../audit/narval-transfer.md) and [on-policy omission](../../audit/narval-onpolicy.md) reports and checked the reference construction and sampled action mask. Revisited the original proof and literature map. The existing k3 gradient and binary-root citations are reused with locations in [ANCHOR.md](ANCHOR.md). No new prior art or priority claim. The original PREDICTIONS.md hash remains unchanged. Both trajectory tests passed and the AdamW ratio failed. All extensions here are retrospective.

* [proof] Replacing κ everywhere by κs fails. The miss source remains κrρ, and its sampled coefficient can diverge if the competitor floor falls too far. The proof now uses a lower competitor bound of order κs+κrρ, retaining the effect of the off-diagonal Gram entry. The sufficient step restriction tightens when the direct coefficient dominates. The results include the joint critical clock, a fixed-reference constant, a direct-restoration logarithm, a deterministic logarithmic correction, and a separate joint limit for b/ρ fixed.
* [proof] Omission differs from a zero competitor anchor. The joint limit gives a sign reversal for sufficiently small initial b/ρ. A reduction of the initial competitor mass is also different from reducing only its anchor. Neither gives a general monotonicity result for Adam.
* [num] [ANCHOR_RESULTS.md](ANCHOR_RESULTS.md) gives the measured and modeled contrasts, solver checks and CPU replays. The single-prompt proxy attenuates the timing advantage but makes both copy arms faster. It misses the absolute transfer failure. Matching the product is a poor basis for extrapolating exact incidence from a censored experiment.
* Open assumptions include fixed geometry, constant finite group size, comparable miss reference, the small-step change needed for rare high-weight draws, and no identification of exposure mediation. A stochastic second-order law or an AdamW timing result would require additional work. No experimental code changed and no GPU jobs submitted.

## 2026-12-21 · Jointly rare comparison, shared gradients and matched AdamW steps

[Proposed main text](SHARED.md) · [Proof appendix](SHARED_APPENDIX.md) · [Placement and CPU evidence](SHARED_RESULTS.md) · [New timestamped hypotheses](SHARED_PREDICTIONS.md)

* Scope. Used ANCHOR §6, the prior theory and the previously reported maximum-number and original copy omission evidence. Did not inspect the ongoing copy-anchor study or modify GPU code or protocols. Rechecked the workspace literature map, report and addenda. The k3 identity and Adam moment-ratio antecedents are cited in the text and appendix. The related shared-parameter counterexample in Mei & Osband 2605.11908v1 Thm. 6 concerns a different update. No additional prior art or priority claim.
* [proof] The scalar comparison is strict for s and z with opposite timing signs. The key inequality is F>κs/(α+κ), which keeps the z input to the sensitivity equation positive. Truncated time inversion establishes the exposure order. Only observing the sign of a direct coefficient would not establish that order. The bounded sensitivity integrands also give local elasticities and global multiplicative bounds.
* [proof] A shared competitor gradient reduces two-prompt dynamics to one common competitor displacement and two reinforcement coordinates. Cooperative comparison suffices for strict lifetime ordering. Compact convergence alone did not justify the passage to confirmation. The lower competitor strip and a stopped exponential of each reinforcement variable control that tail. This proof uses nonnegative residual cross-products. Negative transfer can instead yield a bounded symmetric limiting trajectory at every finite time.
* [proof/num] Matching the weighted total of the two reference allocations cancels the expected raw SGD contrast exactly for a common competitor direction. A 90-state check with adaptive normalization breaks the cancellation. History appears even between identical forks through the change of denominator. A fully frozen positive metric cannot represent this effect. No general AdamW timing claim.
* [num] The illustrative transfer reversal holds in both the limit and sampled code. The common .95 budget was chosen after seeing limiting times. A one-prompt explanation in terms of smaller b alone still predicts the wrong absolute direction. The two-prompt example is a sufficient construction, not an estimate of neural geometry.
* Open assumptions. A single shared competitor axis, fixed positive metric, two equally sampled prompts, train-panel alignment and small steps are consequential. More general kernels may couple private flag directions to other prompts. A panel response can also fail because of the readout rather than the training clock. The finite-horizon perturbation bound in Appendix E can deteriorate on rarity-dependent horizons.
* New conjectures were recorded at 2026-12-21 06:15:18 UTC, SHA-256 3efee871018e36c044cde1e31bf8e1308546b543595b53bc4cc30f223f0e9b86, separately from the unchanged original forecast. The cutoffs were chosen to make transfer-deficit explanations falsifiable. No new forecasts were sent to other threads.

## 2026-12-21 · After the verified copy-anchor result

[Implementation specification](MEASUREMENT.md) · [Consolidated theory](CONVERSION.md) · [Appendix](CONVERSION_APPENDIX.md) · [Archive evidence](EVIDENCE.md) · [Manuscript handoff](HANDOFF.md)

* Information set expanded to the completed copy-anchor study, its protocol and the historical results of the two anchor studies. Retain the number joint and matched-product passes, its failed .820 AdamW ratio, the copy joint and matched-product failures and its failed .908 ratio. The copy exposure component passed. No redefinition of the scoring rule. Both previous prediction hashes checked. The new [absolute-scale predictions](CONVERSION_PREDICTIONS.md) were dated 2026-12-21 06:58:35 UTC after the retrospective archive analysis. Their digest is d680816cf3e58341bb5c051d7c3e7cf8f0a1279e497b88963223adfb234fe680.
* [proof] The exact conditional effect is mixed-group probability times the conditional contrast between two complete updates, one retaining and one deleting the M-versus-H reward coordinate. A tagged-draw identity handles repeated misses. In the fixed linear model this factors into exposure, conditional standardized weight, absolute local gain and signed transfer. For AdamW the fixed-denominator part alone factors this way, with explicit adaptive, momentum and nonlinear remainders. Multiplying unweighted snapshot means fails under covariance. Forced replacement is distinct from gradient deletion.
* [proof] Scaling the feature Gram preserves normalized R and Q on duplicate readouts but can make establishment arbitrarily slower while increasing early exposure. A passive panel can also delay confirmation with all train histories fixed. The finite-budget endpoint admits a path-margin bound only with further control of innovation ranges. Capped savings integrate incidence differences over the observed budget.
* [num] Streamed both verified archives read-only. Standardization did not erase the early copy exposure advantage. The cross-task difference in A−B net competitor input was about 2.00 in conditional logit-gradient units. The 7H/1F raw contrast reflects different input sizes as well as projected responses. This does not measure delivered miss reinforcement. Archive and synthetic verification outputs are reproducible from EVIDENCE.md.
* Remaining experiment. Measure matched absolute miss responses locally, on other train prompts and on the held-out panel, plus natural weighting, carryover and competitor terms. Neither sparse landmarks nor historical contrasts establish long-run mediation. No GPU submissions, protocol changes, experimental edits or manuscript edits. Existing literature map and original citations retained, no priority assertion.

## 2026-12-27 · Preservation in generated sorting

[Theory](TRANSFER.md) · [CPU report](TRANSFER_RESULTS.md) · [Handoff](TRANSFER_HANDOFF.md)

* [proof] Split log odds into baseline-weighted string odds and conditional redistribution. The latter vanishes for a single omission. Prefix normalization and changing network Jacobians remain separate issues.
* [num] In the larger archive, rejected a negative average startup transfer explanation. Fixed-weight comparisons favored A in all six projections. Averaging over strings reversed the sign. Full-gradient SGD also reversed at .03, ruling out necessary Adam or sampling effects in this model.
* [Scale record](TRANSFER_PREDICTIONS.md) SHA-256 de4483ef60f5392a4e51dcfde9bc455afb5427239dafba4ae1914133c67070d2. Fresh 384 pairs met both sign criteria. The .45 estimate was uncertain and the archive substantially overstated its magnitude. [Geometry record](TRANSFER_GEOMETRY_PREDICTIONS.md) SHA-256 40972a405f4d57e821a2826db07f5db910d65ee3225c676f5461b8918d3ccd71. Another 192 pairs passed the shared-direction intervention. Rotation missed its redistribution threshold, so reject that joint forecast. Internal records only. One fixed split. No matched neural comparison or continuation inference.
