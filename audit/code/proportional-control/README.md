# Proposed fifth arm for the sorting study

26 December 2026 UTC · Pre-freeze recommendation for independent review. **No training, GPU job, release or spending authorization.** The [four-arm proposal at 935c11f](../reference-bonus/README.md) remains unchanged. This document proposes one additional neutral cell and one ordered test on the existing outcome. No P+ cell or new endpoint.

[Gradient derivation, controls and theory](MECHANISM.md) · [CPU gradient checks](gradient_check.txt) · [Power and budget checks](sequence.txt) · [Original implementation plan](../reference-bonus/IMPLEMENTATION.md)

## Decision

**Add P0 to all 30 blocks. Retain the A0−B0 primary and place A0−P0 second in a fixed sequence.** The first comparison tests whether the allocation effect occurs without a distinct bonus. The second asks whether it survives with equal conditional reference odds, even as the reduced-F reference gives M more absolute mass. This is the narrow causal question the additional arm can answer.

[proof] Your expected conditional contrast is correct at a shared policy. With $d=.9b$ and $c=m/(h+m)$ it is $\kappa d(c-c_0)$ for $c_0=\rho/(a+\rho)$. Its initial expectation vanishes. It can be nonzero in individual groups from step one. P restores the same conditional target more strongly after drift. A positive comparison therefore rules out a change of **target odds** as a necessary condition in this setting. It does not isolate a purely pooled gradient, shared representations or causal mediation.

## Proposed addition

For the fixed training reference $q_A=(a,b,\rho)$, assign P0 neutral rewards $(0,-1.7,0)$ and

$$
q_P=\left(a\frac{1-.1b}{1-b},\ .1b,\ \rho\frac{1-.1b}{1-b}\right).
$$

Compute once from the original scaled training logits, outside autograd. Apply the same additive shift $\log(1-.1b)-\log(1-b)$ to the original H and M log probabilities using log1p, and add $\log(.1)$ to F exactly as in B. Use κ=.1 and the unchanged sampled k3 and neutral reward code. Do not copy A's M log-reference field into P. No offsets to sampling or evaluation logits.

Preserve A+, B+, A0, B0 indices 4j through 4j+3. Append P0 at **120+j** for j=0,…,29. Pair it to the same seed 2710001+10j, initial adapter, empty optimizer, prompt stream and inverse-CDF uniforms, using its own current probabilities. Preserve 600 continuous updates and every existing readout, including the 120, 300, 600 landmarks, the six orders and rare items. No selection by discovery, establishment or interim direction. All 150 complete validated trajectories are required before comparative analysis. Submit matched batches by explicit index lists, since P0 indices are noncontiguous with the rest of each block. Do not condition *training* P0 on the first test.

**Future technical acceptance.** Use explicit reference-factor validation for all five cells. Verify A versus P conditional log-odds and scalar probability identities against float64 construction (absolute log tolerance $2\times10^{-6}$), exact P versus B F log reference under identical arithmetic, larger H and M references for P, unchanged initial logits and streams, and separately recomputed neutral gradients. Require initial M log-reference identity only for the original four. Test the technical fifth cell and archive collector on reserved prompts under separate authorization. Repeat release review before any science. The present CPU work verifies the mathematics and schedule, without validating GPU execution or a five-cell production package.

## Ordered statistical decisions

Use the original mean of **within-display log M/H** over 128 held-out screened displays after update 300. For block j write $D_{Bj}=Y_{A0,j}-Y_{B0,j}$ and $D_{Pj}=Y_{A0,j}-Y_{P0,j}$.

1. **Primary unchanged.** Predict more positive than negative $D_B$. Use the exact two-sided binomial sign test at .05 on non-ties. Require a positive direction and p ≤ .05.
2. **Confirmatory secondary.** Only after gate 1 passes, apply the identical rule to $D_P$. Predict more positives. At either gate with no ties, 21/30 positives are required. Drop exact ties from each test's binomial denominator only. All ties yields p=1. A significant opposite sign at a reached gate contradicts that prediction. Other failures leave it unconfirmed.
3. **Always report both.** Give positive, tied, negative counts, raw two-sided p, exact sign interval, paired mean and median, and whole-block uncertainty using the original 100,000 common resamples across all five cells. Label P descriptive if gate 1 fails, even for a small raw p. Keep signed effects and inconsistencies visible. At a positive gate, a negative mean is discordant. No replacement test, rescue, or modification of the four-cell factorial interaction.

Under independent matched blocks and the sign null, the first true null encountered can be rejected only by its own level-.05 test. This bounds family-wise error without assuming independence across the two comparisons. A fixed sequence keeps full primary power. A purely descriptive P comparison costs the same and makes no second confirmatory decision. The sequence is preferable because the conditional-target question is explicit before data collection. Its cost is that a strong P result cannot be called confirmatory when the primary fails. The shared A0 trajectories do not provide independent replication.

| Observation | Interpretation |
|---|---|
| Both pass | The directional allocation effect occurs with H and M tied, and persists when the reference odds between them are held fixed. This is a relative result. Inspect the existing absolute and denominator readouts. |
| Primary passes, P inconclusive | Evidence for the original neutral contrast. Unresolved whether the change in conditional target was necessary. No inference from different significance labels. |
| Primary passes, P significantly reverses | The predicted direction fails under proportional allocation. Larger M reference, changed conditional restoring strength and sampled dynamics remain possible contributors. |
| Primary fails | Preserve the primary decision. P remains descriptive. A significant reverse primary is contrary evidence. |

The share of the apparent difference attributable to any training path remains unidentified. On the existing outcome, $D_B-D_P=Y_{P0}-Y_{B0}$ gives the change from reallocating within the non-F pool at fixed reduced F. This can be read from the same estimates. It is not a third test, nor should it be divided by $D_B$ to claim mediation.

## Effect size and power [num]

The frozen training prompts have mean M reference .95148% under A and .98202% under P. The average within-prompt relative increase is 3.33%. The reference log M/H gap A−B is +.03275 on average, while A−P is zero by construction. The mean independent-logit first SGD slope A−P is +.003080 per learning-rate unit against +.003141 A−B. These are local calculations. There is no defensible numeric forecast for a 300-update LoRA AdamW effect from the existing bonus runs. In particular, the local ratio .981 is not a retention factor.

With 30 non-tied blocks the pass probability of each individual gate is $\Pr(\mathrm{Binomial}(30,p)\ge21)$ at win probability p. Marginal 80% power needs p=.7491. In a Gaussian location illustration this is .672 paired SD, or .637 log units if the historical bonus SD .949 were to apply. Neither variance nor cross-comparison correlation is known for P0. The sign test does not require the Gaussian illustration.

Joint powers below use the exact multinomial distribution of two win indicators within each of 30 independent blocks. The last three columns vary **indicator** correlation, not correlation between raw arm levels. Fewer informative pairs can change power.

| Win probability B contrast | Win probability P contrast | Marginal B | Marginal P | Both at 0 | Both at .5 | Both at .8 |
|---:|---:|---:|---:|---:|---:|---:|
| .65 | .65 | .358 | .358 | .128 | .204 | .266 |
| .70 | .70 | .589 | .589 | .347 | .429 | .494 |
| .75 | .70 | .803 | .589 | .473 | .533 | .575 |
| .75 | .75 | .803 | .803 | .645 | .694 | .737 |
| .80 | .75 | .939 | .803 | .754 | .778 | .798 |
| .80 | .80 | .939 | .939 | .882 | .895 | .911 |

At equal margins and indicator correlation .5, approximately .773 wins per comparison are required for 80% joint power. At .75 for each, without any dependence assumption the joint pass probability lies between .607 and .803 by the marginal bounds. This design can detect consistent directions. It can easily miss a moderate effect. Existing bonus-by-reference interaction uncertainty is unchanged because P0 supplies no additional factorial blocks.

## Compute and scientific return

Use the [previously measured sorting rates](../reference-bonus/POWER.md), including full post-update evaluation, three supplemental reads, startup, checks and export. The projection per separate job is $75+600(.250714)+3(3.66214)=236.41482$ seconds. The operating provision is 270 seconds per job with a six-minute limit.

| Choice | Runs | Updates | Projected H100 h | Operating h | Scientific ceiling h |
|---|---:|---:|---:|---:|---:|
| Original four | 120 | 72,000 | 7.880 | 9.00 | 12.00 |
| P0 increment | 30 | 18,000 | 1.970 | 2.25 | 3.00 |
| **Recommended five** | **150** | **90,000** | **9.851** | **11.25** | **15.00** |
| Four plus a matched binary pair, alternative only | 180 | 108,000 | 11.821 | 13.50 | 18.00 |

Reserve .50 H100-hours separately for future technical validation. The proposed combined ceiling is **15.50 H100-hours** including validation and all attempts. Scientific ceiling 54,000 GPU-seconds. Charge finished attempts including failures and cancellations, reserve the maximum for outstanding and remaining required jobs and reconcile scheduler discrepancies before retries. Retry documented technical failures only from initialization at the same index with available savings. No previous allocation is assumed.

P0 uses A0 already in the factorial. It tests the exact fixed-odds question with one extra cell. Binary F/non-F pooling requires two new cells for a matched comparison because ordinary A0 still samples H/M reward and k3 noise. It removes those noise channels and changes the trainer. For the present question P0 gives the better return. For isolating whether a pooled direction alone suffices, the binary pair is stronger. No binary cells or alternative scaled or dynamic references are part of this proposal.

## Reproduction and limits

Run in the project directory on CPU with the original calibrated inputs. No cluster connection required.

```bash
export CUDA_VISIBLE_DEVICES="" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
E=audit/code/proportional-control
.venv/bin/python -B "$E/gradient_check.py"
.venv/bin/python -B "$E/flow.py"
.venv/bin/python -B "$E/sequence.py"
```

The checks import the earlier CPU helpers read-only. The analytic first-step Adam example and neutral expected-flow integration use no model training. [Full derivations](MECHANISM.md) include a sign-reversing geometry, a zero-transfer Adam counterexample, matching the conditional restoring strength with a per-prompt κ, and the impossibility of exact samplewise cancellation with a nontrivial ordinary fixed-reference change. All design decisions here await review. The previous protocols, theory and experimental records are unchanged.
