# Do the measured effects survive higher precision?

**Narval · December 22, 2026 · sensitivity analysis [num]**

Restoring the original reference on a group with one penalized competitor raised the rewarded error’s held-out log odds more on number than on copy. **The difference survives FP32 evaluation, but the intervention also delivers a larger input on number.** The data do not establish greater sensitivity per unit of competitor input.

The large discrepancy between first-order predictions and BF16 forward responses mostly disappears in FP32. We evaluated the same BF16-trained parameters and the same original optimizer displacements. The [five prospective scores](results/narval-measure1/scores.json) are unchanged, including four failures. No branch trained beyond 600.

![Directional prediction versus forward response at A landmarks](results/narval-precision1/precision.png)

Both scatter plots use the same underlying optimizer steps. Each point is a fixed landmark. MAE is the mean absolute forward error relative to that panel's directional prediction. The intervals on the right resample independent blocks, preserving both tasks and all three landmarks.

## What changes on A histories

These estimates use 20 paired blocks at 200, 400 and 600, before sampling. The outcome is mean adjusted log(M/H) on a fixed panel of 128 held-out prompts, or mean adjusted M probability on that panel. Probability entries are multiplied by one million. Intervals are descriptive 95% percentiles from 100,000 whole-block resamples, NumPy seed 260124. They cover variation among training seeds conditional on the screens. Paired arithmetic discrepancies are reported separately.

| Intervention and readout | Number | Copy | Number − copy [95% interval] |
|---|---:|---:|---:|
| Restore reference, log odds | .01554 | .00635 | +.00919 [.00352, .01529] |
| Restore reference, probability × 10⁶ | 10.74 | 4.60 | +6.14 [2.24, 10.18] |
| Retain miss reward, log odds | .01941 | .01686 | +.00255 [.00098, .00405] |
| Retain miss reward, probability × 10⁶ | 15.81 | 21.56 | −5.75 [−10.99, −.85] |

**Reference allocation.** In 7H/1F groups the mean signed F coefficient change was .21653 on number and .08187 on copy. The pooled held-out log-odds response divided by pooled F input was .07178 and .07761, a difference of −.00583 [−.01489, .00714]. The identity Δ(response) = mean(rate) Δ(input) + mean(input) Δ(rate), with averages of the two pooled task values, gives +.01006 [.00504, .01507] from the input term and −.00087 [−.00222, .00103] from the rate term. This is a retrospective accounting identity. The reference simultaneously changes H and F, and AdamW is nonlinear. The rates are not derivatives at a controlled common dose. [Input comparison](results/narval-precision1/reference_inputs.csv)

**Source versus transfer.** In 7H/1M groups, retaining the M/H reward coefficient produced a larger local log-odds change on copy (.04704 vs .03670), followed by a smaller change on the other 255 training prompts (.01705 vs .01927) and held-out prompts (.01686 vs .01941). The transfer difference already appears within training. The probability ordering reverses, so the log-odds result alone cannot explain a probability-defined establishment event.

**Ratios.** For the distinct 7H/1M versus 8H substitution, the held-out and local responses were .02205 and .04164 for number, .01989 and .05556 for copy. Their ratios were .529 [.507, .554] and .358 [.333, .386]. Copy/number was .676 [.622, .737], with no nonpositive local denominators in resampling. The original BF16 number denominator interval spanned zero. This change matters for interpreting the failed transfer prediction. The absolute pure reward response on copy remained .868 [.792, .949] of number. All ratios use pooled means. [Numerators, denominators and intervals](results/narval-precision1/precision_ratios.csv)

## Does the pattern persist on B histories?

The 120 B landmarks show the same ordering. Restoring the original reference gives .03340 on number versus .01028 on copy in log odds, a gap of +.02312 [.01090, .03548]. The probability gap is +5.68 [1.65, 9.60] × 10⁻⁶. The pure reward gap is +.00295 [.00153, .00433] in log odds and −5.29 [−8.19, −2.46] × 10⁻⁶ in probability.

The competitor input is .7441 versus .1365. Pooled response per unit of that input is **lower** on number (.0449 vs .0753). The midpoint decomposition gives +.03651 [.02184, .05117] from input size and −.01339 [−.02126, −.00590] from response per unit. Thus a larger unnormalized reference response need not imply greater transfer efficiency. Both the initial reference and the current policy affect the size of the intervention.

## Origin of the numerical discrepancy

| A history, log odds | BF16 forward vs FP32, mean absolute gap | Opposite signs / 60 | FP32 forward vs FP32 linear, mean absolute gap | FP32 full vs twice half step, mean absolute gap |
|---|---:|---:|---:|---:|
| Miss reward, number | .01910 | 12 | .000029 | .000019 |
| Miss reward, copy | .01787 | 18 | .000035 | .000018 |
| Reference, number | .02190 | 20 | .000055 | .000033 |
| Reference, copy | .01751 | 21 | .000012 | .000010 |

The FP32 directional prediction uses the gradient at the same pre-state dotted with the difference of the two actual LoRA displacements. Both displacements include history and the adaptive denominator. Scaling each displacement by one half provides a separate linearity check. None of the 240 A pure or reference log-odds responses changed sign between FP32 forward and FP32 linear. Small residuals can contain curvature, parameter rounding and remaining FP32 arithmetic effects. The main BF16 mismatch is much larger. Gradient reconstruction cannot account for this contrast because both forward evaluations used direct optimizer steps. The original shadow calculation below quantifies reconstruction error separately.

[All paired readings](results/narval-precision1/precision_points.csv) · [Block means and uncertainty](results/narval-precision1/precision_means.csv) · [Numerical discrepancies](results/narval-precision1/precision_errors.csv)

Across both arms and both interventions (480 comparisons), mean absolute forward versus linear discrepancy in log odds fell from .018971 for BF16 to .0000805 for FP32, about 236-fold. BF16 and FP32 forward signs disagreed in 134 cases. FP32 forward and linear signs disagreed in zero. In probability the corresponding counts were 139 and zero. These are arithmetic comparisons at clustered states, not 480 independent trials.

For log odds, write the BF16 residual as the sum of the forward change across precisions, the FP32 forward residual, and the difference between FP32 and BF16 directional predictions. Mean absolute magnitudes were .01881, .0000805 and .001359. Absolute values need not add. Projected gradient reconstruction shifts averaged .0000823 and the FP64 shadow versus actual optimizer-step projections differed by only 1.97 × 10⁻⁹. Forward arithmetic accounts for most of the mismatch.

There is some curvature. The largest FP32 residual, for number B parent 33 at update 600, was .00449 on a reference response of .11084. Twice the half-step response was .10864 versus the linear .10634. Across all 480 comparisons the error of twice the half step relative to linear averaged .0000430. The limited FP32 layout check (four parent states at 200, three contrasts each) had maximum absolute log-odds change 9.54 × 10⁻⁶ between batches of 4 and 16. These sentinels do not bound every state.

## Original BF16 results

Both BF16 layouts evaluated identical displacements at 240 fixed pre-update states. The pure reward comparison retains versus deletes just the M/H reward coefficient on 7H/1M. The reference comparison uses A versus B on 7H/1F. It changes H as well as F. “Projected” uses the archived gradient of the panel at the pre-state dotted with the difference of the actual parameter steps. Columns give mean held-out log(M/H) responses. Intervals are descriptive 95% percentiles from 100,000 paired resamples of 20 seed blocks, with all three landmarks retained, seed 260124.

| A history | Number | Copy | Number − copy [95% interval] |
|---|---:|---:|---:|
| Pure, production 128 | .01779 | .01352 | .00427 [−.00460, .01321] |
| Pure, batches of 4 | .01977 | .01620 | .00357 [−.00382, .01094] |
| Pure, projected | .02027 | .01819 | .00208 [.00033, .00375] |
| Reference, production 128 | .01864 | .00476 | .01388 [.00394, .02386] |
| Reference, batches of 4 | .01802 | .00340 | .01462 [.00744, .02184] |
| Reference, projected | .01679 | .00712 | .00967 [.00337, .01640] |

On B histories the number-minus-copy reference gaps are .02544 [.00987, .04012] in production, .01875 [.00376, .03385] in groups of four and .02432 [.01117, .03750] projected. The pure reward differences are .00294 and .00446 in the two forward layouts, both with intervals spanning zero.

**Probability matters.** For A histories, the production reference contrast in mean M probability differs between tasks by +16.02 × 10⁻⁶ [−5.52, +36.43] × 10⁻⁶. In batches of four the difference is +24.77 × 10⁻⁶ [+13.92, +36.33] × 10⁻⁶. Copy's mean reference response itself switches from +4.68 to −5.22 × 10⁻⁶. The pure reward response in probability is larger on copy in both layouts, with uncertain task differences. This reverses the point ordering in log odds. Avoid translating the log-odds contrast into a claim about the probability endpoint.

## BF16 layout discrepancies versus seed uncertainty

Absolute within-state differences measure layout sensitivity. The SE column describes variation of the production mean over independent blocks. Its scale is smaller because the mean averages over blocks and checkpoints. Sign reversals compare identical interventions under two arithmetic layouts. The 60 observations per row are clustered by block.

| A history | Opposite signs / 60 | Mean absolute layout gap | Production mean SE | Mean absolute forward minus projected | Mean absolute reconstruction shift |
|---|---:|---:|---:|---:|---:|
| Pure, number | 16 | .02558 | .00340 | .01918 | .000080 |
| Pure, copy | 23 | .02387 | .00268 | .01818 | .000050 |
| Reference, number | 19 | .02259 | .00443 | .02206 | .000118 |
| Reference, copy | 20 | .02110 | .00340 | .01754 | .000050 |

B histories have 18 and 15 pure sign reversals, 17 and 20 reference reversals. These discrepancies occur with identical parameters within each pair, so they demonstrate arithmetic sensitivity independently of any gradient approximation. Direct backward was used for the actual steps. Replacing it by reconstruction in the shadow projection changes the projected response far less than the observed layout effects. Projecting the actual parameter step versus the direct FP64 optimizer calculation changes these A responses by about 2 × 10⁻⁹ in mean absolute value. Neither discrepancy explains the typical forward residual. A small signed mean gap can hide large cancellations across states.

The previous **unscored** precision checks at one state per task gave FP32 forward versus FP32 directional responses of .023451 versus .023366 on number (external record) and .006342 versus .006331 on copy (external record). The number BF16 layouts gave .06479 and −.00858. These controls suggest a numerical explanation, but cannot quantify the role of curvature over the scored population.

All fixed-state readings (external record) · Means and paired intervals (external record) · Sign, absolute and RMS discrepancies (external record) · [Analysis](code/narval/precision_summary.py)

## Original on-path accounting in BF16

The [independent archive audit](code/narval/check_cumulative.py) checked the implementation against [CUMULATIVE §§1–2 and 5](../research/grpo-timing-theory/CUMULATIVE.md) and [ESTIMATION](../research/grpo-timing-theory/ESTIMATION.md). All 693 mixed groups reuse the ordered draws, same standardization, KL and signed competitor coefficient, with only the miss reward contrast removed from the other branch. Their full readouts match parent measurements. All other updates contribute zero immediate reward effect. This archive check required no additional GPU forks. At all 48,000 prefixes the direct signed sums agree with observed progress within 1.57 × 10⁻¹⁷ in probability and exactly in recorded log odds.

| A − B, mean held-out probability × 10⁶ | Immediate X (paired SE) | Remaining Z (SE) | Progress (SE) |
|---|---:|---:|---:|
| Number | −108.2 (108.6) | +857.0 (131.9) | +748.8 (110.6) |
| Copy | −1.2 (93.9) | +722.8 (277.0) | +721.7 (270.9) |

The two tasks have very similar early **probability** advantages despite different log-odds gaps. The optional predictable lagged control increased paired probability SEs to 123.2 and 173.1 × 10⁻⁶. Retain the literal sums. They have unit weights and telescope on the fixed panel. Their expectation over parent training equals expected integrated conditional reinforcement. The six stratified times separately estimate conditional totals using the 45-count projection plus sampled forward residual. They do not reconstruct every realized path. Ordered and canonical groups can differ numerically. Neither sum measures a long-run mediation fraction. Z includes earlier reward effects transmitted through optimizer history.

Block totals (external record) · Paired SEs and leave-one-out ranges (external record) · Step accounting (external record)

## Calibration, recovery and allocation

The backup and recovery report (external record) documents archive custody and replay acceptance. All 80 original post-600 states were reconstructed and saved, and all 240 fixed states passed the archived BF16 equality checks. On each, [the replay](code/narval/precision_replay.py) recovered five actual parameter steps using the production backward pass, matching each archived post-step readout, alternative layout, gradient norm and step norm. The primary panel used the original batch of 128. Alternative BF16 used four prompts at a time. After recovering the steps, the same base weights were cast to FP32, with TF32 disabled, retaining adjustments and temperature. This improves the arithmetic but cannot recover precision already lost in the BF16 weight values. All models were in evaluation mode. The same displacements were applied without changing the historical policies or optimizer trajectories.

FP32 used batches of 16 for forward evaluation and four for directional derivatives. At the first landmark of the first block in each task and arm, we also evaluated the same FP32 responses in batches of four. See [layout checks](results/narval-precision1/layout_checks.csv). Arithmetic changes in an individual probe are distinct from training-seed uncertainty. These checks do not show what training entirely in FP32 would have done.

Calibration [job] used 447 and 494 seconds on A100 2g.10gb slices, projecting 10.46 slice-hours for all 80 parents. Arrays 13014791 and 13014863 completed the remaining 38 A and 40 B histories in 16,046 and 16,083 slice-seconds. Actual fixed replay cost including calibration was **9.19 slice-hours**, peak allocated memory 7.92 GB. No retries were needed. The raw fixed archive (external record) from collector 13014916 passed local SHA-256 verification against `03364e192921e7af5d1b4ffd471cd666275a090cf08238e1e948c16a3a0d0ede`. Per-parent measurements (external record) report internal rather than scheduler time.

## Natural-group sensitivity status

The separate [held-out replay](code/narval/precision_natural.py) recovers exactly the two displacements for each previously identified mixed group. The original archive stored the step norms and responses but did not store the displacement vectors. This step uses the original ordered group and original history, verifies the BF16 response and step norms, then re-evaluates in FP32. It also evaluates both endpoints in the same precision to avoid combining different arithmetic in a telescoping sum. There are no new draws and no new training.

The natural calibration jobs 13014878 used 57 and 79 seconds on two parents with two and three mixed groups. Array 13017401 covers the remaining 78 parents, with dependent collector 13017402. The shared connection closed while this array was running. Final completeness, costs and FP32 cumulative comparisons await retrieval. The earlier BF16 sums above remain the original study results.

## Reproduction

From the repository root with the archived study and the fixed replay tar available, use the following. All outputs stay under the audit directory.

```sh
C=audit/code/narval
O=audit/results/narval-measure1
D=audit/results/narval-precision1
export MPLBACKEND=Agg
tar -xf "$D/fixed-records.tar" -C "$D"
.venv/bin/python -B "$C/precision_summary.py" "$O/measure.tar" "$D" --replay "$D/results"
.venv/bin/python -B "$C/precision_inputs.py" "$O" "$D"
.venv/bin/python -B "$C/precision_accounting.py" "$O/measure.tar" "$D/results" "$D"
.venv/bin/python -B "$C/precision_figure.py" "$D"
.venv/bin/python -B "$C/test_switch_prep.py"
```

The [switch plan](code/narval/switch-protocol.md) and [forecast addendum](code/narval/switch-forecast-addendum.md) preserve distinct statistical and theory decisions. No switch continuation was launched.
