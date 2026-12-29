# Proposed descriptive contact diagnostic

27 December 2026 UTC · addendum to [the four-cell protocol](../PROTOCOL.md) for review. No new directional decision, threshold, intervention, exclusion or stopping rule. Keep the primary analysis on its original time scale. This is a decomposition of paired outcomes and makes no mediation claim.

## Boundary and identity [proof]

For each matched block j and history h, use the new continuation clock. The parent is t=0. Let τ be the first update with between one and seven M samples, including F/M groups with no H. The standardized reward score changes in these groups because the SD includes a positive offset. A mixed group identifies the opportunity for divergence, even if the post-update parameters round to identical values. Require independent trace validation. M-only groups do not count.

Let δ(t) be the displayed held-out M probability after the bonus update minus its paired neutral value, averaged over the 128 prompts. Until contact the two states are identical. In particular δ(t)=0 for t<τ. Use the update **at** contact in the remaining period. It is the first evaluation that could reflect the reward assignment.

    T = 2,400
    W = (T − τ + 1)/T
    V = sum of δ(t) over t=τ,…,T divided by (T − τ + 1)
    C = sum of δ(t) over t=1,…,T divided by T = W V

The equality follows by deleting only the verified zero prefix. The numerator of C is the cumulative bonus effect in omission-probability units. If τ=1, W=1. If τ=T, W=1/T. If there is no contact, require full identity, store τ and V as null, W=0 and C=0. Do not evaluate zero times a missing value. Negative V and C remain negative. In every case |C|≤W. Keep the directly computed C for the interaction. Check the factorization to absolute error 2e−15 in float64. Never silently force a nonzero prefix to zero.

Equality checks cover parent, streams, held-out logits, scheduled logits, sampled actions, advantages, reward score, k3 weights and scores, parameter and gradient digests, moments, step counters and RNG state. At τ the pre-state and sampled k3 terms must still agree. Advantages and standardized reward scores must change. Subsequent trajectories can differ. The common prompt and uniform sequences remain matched through T. An identity failure blocks analysis for investigation. It cannot be used to drop a pair.

## Reporting the joint distributions

Keep one record per block containing both histories, τ, W, V, C and I=C_A−C_P. Show both full scatter distributions (W,V), label the no-contact count separately and show the paired C distribution. Do not place no-contact blocks at V=0. Show number at risk and contact incidence on the continuation clock. Compare the levels of W, the sign and spread of V among contacted paths with their denominators explicit, and the unconditional signed contributions C. Include the joint table so timing and intensity can be inspected together without binning. The mean of products is generally different from the product of means.

For a fixed display of contributions use the existing landmarks. Bins are 1–120, 121–300, 301–600, 601–1,200, 1,201–1,800, 1,801–2,400 and no contact. For history h and bin k show count and mean across **all 30 blocks** of C_h times the indicator for τ_h in k. Every other block contributes zero to that bin. Subtract these two history-specific quantities within each block for contributions to I. The two histories in a block may enter different bins. Summing contributions must recover the full mean effects. These are signed contributions to observed differences, not effects within a common subgroup.

Use the protocol's single paired resampling matrix for W, incidence, C, I and bin contributions. Retain all blocks in the bootstrap. No inferential test for this diagnostic. Conditional V is a descriptive value for contacted blocks only. The intensity term still mixes time available, policy dynamics, later exposure, changing references relative to the policy and chance. Contact depends on the inherited policy, so a comparison conditional on τ cannot identify a causal pathway. The comparison also cannot extrapolate what uncontacted paths would do with more time.

## Review implementation

[tracecheck.py](tracecheck.py) enforces the paired boundary and computes the factors. [factorial.py](factorial.py) produces the joint records and full-denominator contributions. [independent.py](independent.py) reconstructs the quantities using separate log-sum-exp arithmetic on raw panel scores. tests.py (external record) includes first, intermediate, final and no-contact cases, every landmark edge and deliberate corruption. The primary sign decision and benchmark remain in the v2 proposal pending the independent statistical review.
