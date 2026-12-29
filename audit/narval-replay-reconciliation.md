# Immediate reward deletion and optimizer history

**December 23, 2026 · retrospective analysis [num] · historical natural FP32 replay verified.** A one-update deletion measures the immediate effect of a reward term. It cannot determine how much of the later trajectory that reward caused. In particular, a residual larger than the immediate contrast is compatible with substantial delayed reinforcement through AdamW.

The [original five scores](results/narval-measure1/scores.json) are unchanged. R passed. Q, penalty, local and absolute failed. No readout in this report changes those decisions or enters the switch forecasts (external record).

## Recomputed from the archive

A−B contrasts in mean held-out y = log(M/H), accumulated over updates 1–600. Intervals are descriptive 95% percentiles from 100,000 matched resamples of the 20 seed blocks, NumPy seed 990002. All cells and observations of each sampled block stay together. The paired intervals quantify seed variation conditional on the screens. They do not quantify uncertainty in the frozen-gradient approximation.

| Quantity | Maximum number | Copy |
|---|---:|---:|
| Observed BF16 change in y | +.983 [.777, 1.198] | +.538 [.323, .829] |
| Realized one-step deletion, BF16 | −.020 [−.102, .054] | −.007 [−.062, .050] |
| Conditional BF16 estimate with forward corrections | +.042 [−.037, .113] | −.001 [−.062, .056] |
| Conditional first-order estimate | +.046 [.036, .058] | +.021 [.002, .038] |
| First-moment sensitivity, auditor’s 400 terms | +.476 [.364, .603] | +.223 [.058, .376] |
| First-moment sensitivity, truncated at update 600 | +.432 [.329, .548] | +.202 [.044, .344] |

Reconstruction code (external record) · 80 parent rows (external record) · Log odds and probability estimates (external record)

1. The realized estimator sums the held-out difference between the actual update and an otherwise identical one-step fork deleting the M/H reward coefficient. It retains the group, KL, pre-state and optimizer history. The effect is zero outside mixed-M groups. The archive contains 693 mixed groups across all 80 prefixes. These are realized ordered draws. The estimator targets an expected immediate sum over training randomness and need not equal its conditional counterpart on these paths.
2. The randomized estimator samples one time per 100-update stratum on each parent, giving 480 states. At each state the first-order calculation averages the projected full-minus-deletion response over all 45 count vectors, 35 mixed, and weights the stratum by 100. The conditional BF16 calculation adds the forward residual using the stored dominant-count and sampled-tail weights. Both totals and the realized sums reproduce the archived parent summaries. First order resolves a positive contrast in y on each task under this approximation. For mean M probability the corresponding contrasts in millionths are +102 [68, 150] and +65 [−4, 147]. Log odds and event probability need separate interpretation.
3. The projection, the BF16 corrected conditional estimate and a realized FP32 replay differ in approximation, sampled groups or both. Their differences cannot all be assigned to numerical error. A same-group, same-displacement change of evaluation precision isolates a much narrower comparison.

## Higher precision, separate from the scores

The [fixed landmark analysis](narval-precision-replay.md) changed evaluation arithmetic on the same recorded optimizer displacements. In 480 fixed intervention comparisons the mean absolute forward-versus-directional discrepancy in y was .018971 for BF16 and .0000805 for FP32. BF16 and FP32 forwards disagreed in sign 134 times. FP32 forward and directional estimates disagreed in sign zero times. These are clustered measurements of fixed interventions at 200, 400 and 600. They support the numerical concern in [review 04](independent-review/04-numerical-sensitivity.md). They do not determine the sign of the sum over naturally occurring groups. The randomized 480 states are a different sample.

**Natural groups [num].** Evaluating the same realized deletions in FP32 gives a positive immediate A−B log-odds contrast on number. On copy the estimate is positive but its interval includes zero. Both are close to the randomized first-order estimates. The uncertainty on the paired change in precision includes zero on both tasks, so a change of sign in the point estimates alone cannot establish systematic bias. There is also no resolved number-minus-copy difference in the natural FP32 contrast (+.0228 [−.0010, .0468]).

| Held-out y over 1–600 | Maximum number | Copy |
|---|---:|---:|
| FP32 realized deletion, A and B means | .1455 and .1063 | .1344 and .1180 |
| FP32 realized deletion, A−B | +.0392 [.0170, .0628] | +.0164 [−.0057, .0434] |
| FP32 minus BF16 on the same groups, A−B | +.0591 [−.0128, .1423] | +.0235 [−.0255, .0726] |
| FP32 minus randomized first order, A−B | −.0071 [−.0284, .0141] | −.0049 [−.0280, .0210] |
| FP32 endpoint progress, A−B | +1.0364 [.8121, 1.2775] | +.5506 [.3124, .8763] |
| FP32 remainder, A−B | +.9972 [.7870, 1.2216] | +.5343 [.3126, .8356] |

For probability, the immediate FP32 contrasts in millionths are +50.2 [−2.0, 101.7] and +50.6 [−41.6, 149.2]. Both intervals include zero. The table uses the common seed 990002 for cross-estimator comparisons. The full deletion accounting (external record) uses seed 260124 for the direct contrasts including the task difference, giving small percentile differences. All intervals are descriptive. The residual uses FP32 at both endpoints as well as within each fork.

**Verification.** Calibration 13014878 (2 parents), array 13017401 (78) and collector 13017402 all completed. The downloaded archive (external record) matches the cluster and collector SHA-256 `b7eb8be867318589fed0763439a206d4b4e6ec3ce1c0345a96b88ac711de6d12`. All 80 live post-600 hashes matched. The embedded fixed records, input manifests and natural code hashes (external record) agreed with local copies. The accounting script (external record) matched all 693 trigger times and original BF16 readouts exactly against the frozen measurement archive. No post-600 training was required.

The [replay](code/narval/precision_natural.py) checks original BF16 forwards, actual and deleted optimizer displacements, initial and final panels, then evaluates the same parameters on a float-cast backbone with TF32 disabled. Training remains BF16. Across 693 pairs (external record), 226 log-odds and 250 probability responses had opposite signs between BF16 and FP32. Mean absolute change in y was .02120 per deletion. Rebatching the first trigger per parent in FP32 from 16 to 4 produced zero sign reversals in y or m across 80 sentinels (external record), with maximum absolute changes .00002063 and .000000122 respectively. These probes cannot bound every state. All observations are clustered by block.

## What the momentum calculation changes

For the first moment, the current gradient's bias-corrected weight is q_t = (1−.9)/(1−.9ᵗ). With the denominator, readout gradient and future inputs treated as fixed, the ratio of summed numerator weights to the immediate weight is

    sum over k of .9ᵏ (1−.9ᵗ)/(1−.9ᵗ⁺ᵏ).

The [auditor](independent-review/02-measurement-identification.md) uses k = 0,…,399. The ratio is 6.40 at t = 5, 9.98 at 50 and approximately 10 at 200. This extrapolates some late contributions beyond the measured horizon. The second calculation restricts k to 0,…,min(399,600−t), giving exactly one term at t = 600. Neither calculation simulates a continuation.

| Weighted contrast divided by observed BF16 progress contrast | Number | Copy |
|---|---:|---:|
| Auditor’s 400 terms | .485 [.361, .645] | .414 [.121, .786] |
| Through 600 only | .440 [.318, .593] | .375 [.093, .725] |

These are ratios of paired means, recomputed within resamples. They reproduce the auditor’s explicit share lines for the first row. The synthetic comparison (external record) found immediate-to-propagated ratios .117–.165 for Adam and about one for SGD in its own setup. It illustrates the problem but supplies no calibration for neural training.

The identity progress = ΣX + ΣZ assigns delayed first-moment effects, changing second moments, policy feedback, other inputs and any offsetting measurement error to the remainder. Multiplying an entire nonlinear deletion response by ten would also amplify terms that do not follow the first-moment recurrence. The observed tracking of y with x admits a shared-policy explanation too. A propagated intervention would be needed to separate these accounts. The optimizer restart comparison (external record) tests sensitivity to inherited optimizer state at 600. It cannot identify a reward-specific mediated fraction.
