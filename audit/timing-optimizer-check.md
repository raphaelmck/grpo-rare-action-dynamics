# Optimizer control verification, December 12, 2026

The reviewer supplied the original optimizer-control outcomes and files before this check. Rerunning those configurations is retrospective reproduction. The previous timing protocol already existed locally and its original results were known before this commit.

## Additional comparison on identical discovery states

Question: does changing the optimizer **starting with the discovery batch** suffice to reverse the full-minus-omit-flagged contrast on the four-prompt task?

Use the baseline four-prompt task, two existing 256-path streams, group size eight, zero flagged–missed feature overlap and the same prompt and action uniforms as the original experiment. Every path uses full k3 with κ = 0.1 and Adam (learning rate 0.015, ε = 10⁻⁸) up to sampling its first positive-advantage miss. From that exact state, compare full k3 and k3 on all except flagged samples, at κ = 0.1. Apply each mask starting with the event batch under each of four post-discovery optimizers: Adam with ε of 10⁻⁸, 10⁻⁶ or 10⁻⁴ retaining both moments and the clock, or plain SGD with learning rate 1. Preserve the event batch, future uniforms and all pre-discovery updates. Undiscovered paths continue on the common pre-discovery policy.

Count establishment by 2,400 updates from initialization over all 512 paths. Use the existing 10% threshold for 20 consecutive updates. Predict full minus omit is negative for the original Adam ε and positive for post-discovery ε = 10⁻⁴ and SGD. The intermediate ε is descriptive. Report paired 95% bootstrap intervals for each difference, resampling path IDs within stream (10,000 replicates, seed 74103). Reproduce the original two default-ε arms path by path and verify identical discovery times across optimizer and mask arms. This is a targeted follow-up motivated by the review, using the existing task and noise streams.
