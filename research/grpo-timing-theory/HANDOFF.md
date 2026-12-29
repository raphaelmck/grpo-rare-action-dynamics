# Manuscript handoff · Exposure, reinforcement and establishment

21 December 2026. Research notes only. No manuscript or experiment has been edited.

**Central claim.** Moving reference mass away from a penalized competitor reduced early sampling opportunities for the rewarded error in both tasks. The large finite-budget establishment contrast transferred poorly. Both the conditional miss-draw and standardized reward-input advantages survived on copy. There is no direct measurement yet of how much a rewarded miss moves the policy on other prompts. The two studies therefore motivate measuring the conversion of opportunities into delivered updates.

## Main paper

1. Lead with the paired [evidence table](EVIDENCE.md). Retain the two failed one-step ratios, the failed copy joint and matched-product criteria, event counts, capped times and joint censoring. Say the exposure component replicated. Do not call the exposures equivalent or the three copy failures a success. The historical raw probe changes competitor reference, not miss reward. Keep the coefficient replay explicitly retrospective.
2. Use [CONVERSION §§1–3](CONVERSION.md) for the count-level update, the conditional mixed-group identity, the local-strength and transfer factorization with its AdamW correction, and why R and Q need absolute magnitudes. This is the link from training logs to a causal one-step probe. It is not a long-run mediation identity.
3. Use one timing theorem family. State [SHARED Theorems 1–2](SHARED.md) for joint rarity with the single-prompt case first. The scalar case establishes opposite signed dependence on reference scale and starting competitor prevalence. The two-prompt case shows exactly where shared competitor suppression and cross-prompt miss reinforcement enter. Include the independent-logit weak-penalty scaling as a short corollary with the conditions of [ANCHOR §§2–3](ANCHOR.md), only if the paper discusses matching κs. At fixed positive κ the exact product claim is false.
4. Include one short [exposure counterexample](CONVERSION_APPENDIX.md) and the capped-time area interpretation. Under matched geometry the theorem orders both exposure and timing via the dynamics. Across geometries higher exposure can accompany arbitrarily slower establishment. No claim that neural training follows a deterministic threshold law is supported.
5. The next primary figure should show absolute local, other-training and held-out controlled miss effects at matched states. Alongside them show standardized input, competitor contribution, fixed-denominator and full optimizer projections. A transfer ratio by itself is insufficient.

## Appendix

Keep the stochastic localization, limiting constants, weak and direct-restoration regimes, finite-rarity correction, omission sign reversal, general sensitivity bounds, kernel counterexamples and optimizer attribution in [THEORY](THEORY.md), [ANCHOR](ANCHOR.md) and [SHARED_APPENDIX](SHARED_APPENDIX.md). Use [CONVERSION_APPENDIX](CONVERSION_APPENDIX.md) for the additive counterfactual convention, composition interaction, exposure counterexamples and finite-budget certificate. The finite-bound margin can be vacuous without stepwise range information. Its role is to clarify what the data would need to support a probability claim.

Prior-art positioning follows the existing workspace map and [research log](LOG.md). The expected k3 gradient and binary group identities are known. Results marked [proof] are proved in these notes without a priority assertion. The current GPU evidence tests intervention forecasts, not rarity exponents. A general AdamW convergence or causally identified exposure-mediated share is outside these results.

## Next experiment and records

[MEASUREMENT.md](MEASUREMENT.md) is the implementation specification. First do fresh paired A snapshots with one real optimizer step on 7H/1M, the same group with only its miss reward contrast removed, and 8H. Score the original shared forecasts unchanged. Retain the competitor probe as a distinct intervention. Add natural count weighting and independently sampled time strata for both A and B to estimate delivered cumulative progress. Without these extra states report only landmark effects.

* [Original predictions](PREDICTIONS.md) and the [copy transfer protocol](../../audit/code/narval/copy-anchor-protocol.md) retain the original criteria.
* [Shared-gradient tests](SHARED_PREDICTIONS.md) remain unchanged. No previous 7H/1F ratio is a score of R or Q.
* [Absolute-response tests](CONVERSION_PREDICTIONS.md) were recorded separately **after** both historical anchor outcomes were known. They are predictions for future probes only.
