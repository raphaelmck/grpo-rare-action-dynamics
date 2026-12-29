# Which sampled k3 terms preserve the rewarded error?

Freeze before submission. This exploratory follow-up uses the 20 known [mechanism study](mechanism-protocol.md) clamp histories. We have seen both natural forks. The unit is a paired training seed on a fixed task. This experiment tests the 120-update logit effect, with no inference about long-run establishment.

## Matched branches

Use the original Qwen3-1.7B training configuration and seeds 82001 + 10j, j = 0,…,19. Reconstruct each clamp prefix through update 600 from its logged groups and natural KL draws. Verify policy probabilities, prompts, rewards, start gap and first branch draws against the previous run. Clone the adapter and Adam state, including the optimizer clock, before every continuation. Preserve the original reference, temperature, grading, sample standard deviation plus 0.0001, optimizer and prompt order. Use only the original A100 2g.10gb slice type.

For steps 601–720 replay the **entire reward group** of the prior no-KL continuation at each update in the primary experiment. Repeat with the prior k3 continuation as a sensitivity check. Reuse computations for identical tapes. Reward draws, their order and standardized advantages are fixed within each tape. Use the recipient's current log probabilities without importance weighting. Draw KL samples on policy using the original common uniforms. These draws can diverge between branches. Compare no KL on the first tape and full k3 on the second against their original on-policy trajectories.

Cross three binary indicators for sampled correct (C, bit 1), penalized runner-up (R, bit 2) and rewarded miss (M, bit 4). Evaluate all eight subsets. Each enabled sampled term contributes 0.1 times k3, averaged over all eight draws with disabled terms set to zero. The mask applies to the sampled role, before differentiation through softmax. It does not zero a selected logit coordinate. No renormalization by the number of enabled draws. These are gradient interventions and need not themselves be KL divergences.

## Endpoints

Measure the mean adjusted miss-minus-correct logit gap across the same 128 evaluation prompts, after 1, 30, 60 and 120 updates. Larger gaps mean higher geometric mean miss-to-correct odds. Primary contrast at 120 is all minus omit-runner-up (CRM − CM), predicted positive. Report positive, negative and exact ties plus a two-sided exact paired sign test on nonzero differences at 0.05. This tests the direction of the conditional effect across seeds. Report the paired mean difference and descriptive paired percentile 95% interval using 100,000 resamples of 20 seed blocks with NumPy default_rng(84000).

Also report full versus none, each role alone versus none, each leave-one-out difference, and each role's marginal effect averaged equally over the four subsets of the other two roles. Include held-out mean miss probability and realized on-policy KL draw counts. Treat all other comparisons and the second tape as descriptive. A positive full effect alone cannot identify the runner-up as the driver. Inspect whether the effect survives omission and whether runner-up alone reproduces it. Allow interactions and distinguish a term that is rarely sampled from a term whose observed contribution is small.

No seed exclusions, outcome-dependent changes or replacement. Retry technical failures at the original index. Use the mechanism archive with SHA-256 833f7bf64cb676861bc53de14b9e45715abed5c4cb520b8612461ed9d5d858d7. Submit one job per seed from the private action1 folder using `sbatch action.sbatch`.
