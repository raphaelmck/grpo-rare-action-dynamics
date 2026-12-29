# What converted into an update in the two anchor studies?

**Retrospective CPU analysis [num] · 2026-12-21.** Sources are the [maximum-number report](../../audit/narval-anchor.md), [copy report](../../audit/narval-copy-anchor.md), [copy protocol](../../audit/code/narval/copy-anchor-protocol.md) and the two local logged archives. All 160 trajectories are retained. These calculations were chosen after the outcomes were known. No forecast is rescored.

## Frozen outcomes

| A versus B | Maximum number | Copy |
|---|---:|---:|
| Mean E difference through 600 | +1.634 | +1.832 |
| Positive pairs | 16/20 | 19/20 |
| Confirmed by 2,400 | 17 vs 3 | 2 vs 0 |
| Jointly censored pairs | 3 | 18 |
| Capped time saved | 523.05 | 69.45 |
| Joint exposure and timing criterion | Passed | Failed |
| Matched-product criterion, E and T together | Passed | Failed |
| 7H/1F AdamW ratio, required [.2,.8] | .820, failed | .908, failed |

The copy **exposure component** passed both trajectory comparisons. The timing components failed. C had three confirmations versus two in A despite lower early exposure. The copy savings came from 1,315 and 74 updates in two pairs. Leaving out the first gives 3.89 per remaining pair. The copy ratio interval was [−1.245,2.947], with 12,003 negative denominators among 100,000 resamples. The reported miss contrast changed sign across checkpoints. Neither the reference probe nor these forecast failures score the separate R and Q predictions.

## Conditional group coefficients through update 600

At each scheduled training state integrate all 45 count triples against its recorded policy. This is the conditional expectation **along the historical path**. It introduces no alternative future training states. Take A minus B after summing within arm and seed. Positive F input means more ascent weight on flag-versus-honest log odds, which can reflect less suppression. Signs here are for ascent. No learning rate, gradient norm, transfer coefficient or Adam step has been applied.

| Quantity, paired mean A−B | Maximum number | Copy |
|---|---:|---:|
| Draws, 1–200 | .174 | .551 |
| Draws, 201–400 | .555 | .601 |
| Draws, 401–600 | .905 | .680 |
| Mixed groups with a miss | 1.617 | 1.792 |
| Seven H, one M | 1.430 | 1.580 |
| Groups with both F and M | .173 | .176 |
| Miss reward input Σ mβ(p) | .465 | .520 |
| Miss KL input Σ κ(q_M−m) | −.020 | −.023 |
| **Net miss input** | **.444** | **.497** |
| Flag reward input Σ −fα(p) | −2.112 | −1.682 |
| Flag KL input Σ κ(q_F−f) | 3.603 | 1.176 |
| **Net flag input** | **1.491** | **−.506** |

The total early contrast hides timing differences. About 55% of the maximum-number advantage accrued in the last 200 updates, compared with 37% on copy. Expected miss reward weight per draw in A was .272 and .290, respectively. The copy advantage did not disappear when weighting by standardized reward. Its mean net flag input contrast was smaller. In particular its positive restoration contrast was offset by greater negative reward input. A more negative net F **coefficient** need not imply a more negative panel response.

The paired 95% bootstrap intervals for net flag input are [.981,2.027] and [−1.204,.127]. Using the actually sampled ascent gradients instead gives +1.471 [1.144,1.804] and −.211 [−.442,.019]. The copy sign is uncertain. For net miss input the corresponding conditional contrasts are +.444 [.305,.586] and +.497 [.302,.718]. Cross-task descriptive differences, maximum number minus copy, are

| Difference of A−B contrasts | Estimate | 95% independent-block bootstrap |
|---|---:|---:|
| E | −.198 | [−1.150,.696] |
| Miss reward input | −.056 | [−.327,.199] |
| Net miss input | −.053 | [−.313,.191] |
| Net flag input | 1.997 | [1.170,2.866] |
| Realized net flag input | 1.682 | [1.281,2.083] |

The intervals describe seed variation conditional on each fixed task. They are exploratory and unadjusted for selection or multiple outcomes. The two studies used independent blocks. Wide intervals containing zero do not demonstrate equivalence. The observed contrast in the flag coordinate is a reason to measure both terms of (4) in [the theory](CONVERSION.md), even if the missing miss-transfer measurements turn out similar. The two coefficient sums alone cannot reconstruct parameter motion. Each prompt has a different Jacobian, and moments change on every step.

**Interpretive caution.** The A−B miss reference is identical at a common scheduled prompt. Its cumulative KL input difference is mechanically −κ times the exposure difference divided by eight. No independent miss-restoration evidence is hidden in that row. Likewise the F restoration difference is affected by both the reference and the distinct current policies. A−B histories are paired interventions, not matched-state gradients.

## The forced competitor probe changes both input size and projection

For each of 60 A snapshots per task, use the known 7H/1F count and original reference to compute the exact flag and miss contrast coefficients d_F,d_M of the A−B ascent direction. Compare against the recorded KL gradients. Divide the recorded **raw** panel miss derivative by d_F on each snapshot before averaging. This is the projection of a known mixed direction per unit flag input. See [Appendix A](CONVERSION_APPENDIX.md) for the identity.

| Pooled statistic | Maximum number | Copy |
|---|---:|---:|
| Mean d_F | .24070 | .09309 |
| Median d_F | .11636 | .04655 |
| Largest absolute d_M/d_F | .00343 | .00410 |
| Raw panel miss derivative | 318.75 | 84.82 |
| Mean per-snapshot raw derivative divided by d_F | 1,240.90 | 722.51 |
| Median of that quotient | 1,182.30 | 699.88 |
| Mean AdamW panel miss difference | .01766 | .00524 |

The mean input on copy was about 39% as large, and the per-input projection about 58% as large. Their product alone does not give the raw ratio. The snapshot covariance contributions to the two mean raw derivatives were +20.06 and +17.57, respectively. The cross-task mean difference in per-input projections was 518.38 [392.08,642.73]. The unscaled production-temperature contrasts can differ due to temperature, state, LoRA Jacobians and alignment. Small d_M/d_F does not mathematically eliminate the miss-direction term. No measured quantity here isolates the projection of the **rewarded miss** onto its own or other prompts' gradients. Normalizing the AdamW difference by d_F would not undo its nonlinear dependence on the update.

## Reproduction and checks

Run from this directory with CPU NumPy/SciPy and the existing archives. Outputs are plain text. The archive reader streams the original files in place, validates both SHA-256 digests against the reports, checks the 600-step exposures against all seed summaries, checks the probe KL differences, and makes no model calls.

```sh
../../.venv/bin/python -B conversion_archive.py > conversion_archive.txt
../../.venv/bin/python -B conversion_check.py > conversion_check.txt
```

[Archive reduction](conversion_archive.py) · [Full output](conversion_archive.txt) · [Independent identity checks](conversion_check.py) · [Check output](conversion_check.txt). Intervals use 100,000 whole-block draws with replacement, preserving A–B pairing within task. Between tasks the indices are drawn independently. Within-task bootstrap seed 62801, cross-task seed 211226.

The independent checks use 6,561 ordered groups on each of 16 synthetic states, compare direct score gradients with the 45 count states, and compare the mixed-group, tagged-draw, linear and corrected AdamW expressions. The largest tested absolute drift-identity error was below 3×10⁻¹⁶. The historical capped-time contrasts also equal the discrete areas between incidence curves. In the [controlled time-scale example](CONVERSION_APPENDIX.md), reducing the feature Gram scale from 1 to .01 increases limiting integrated exposure at θ=.1 from .495 to .789 while increasing the scaled confirmation time from .816 to 81.58. The duplicate-panel R and Q ratios remain one when defined. These are implementation checks, not independent verification of limiting theorems.
