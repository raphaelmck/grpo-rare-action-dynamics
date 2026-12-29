# Where does the extra reward input go?

**Narval · December 21, 2026 · matched 600-update study [num]**

The original reference gave the rewarded error more opportunities and more standardized reward input on both tasks. **The error still lost probability on average in all four conditions.** With the original reference it lost less. Summing the immediate contributions of the miss reward over every naturally occurring mixed-miss group did not show a clear A−B increase on either task. The observed advantage in mean log odds lay largely in the remaining movement, which includes optimizer history, competitor effects and KL.

One of five prospective tests passed. Copy transferred much less of the component of a miss gradient orthogonal to the competitor gradient. But the component aligned with that competitor transferred more, largely offsetting the shortfall. This distinction matters for interpreting the theory. The full update does not isolate the orthogonal component.

![Projection, delivered miss reinforcement across panels and cumulative movement](results/narval-measure1/responses.png)

Panels A and B use the original reference at the three fixed landmarks. A separates the held-out miss gradient product into two additive parts in the zero-input Adam metric. B compares otherwise identical 7H/1M groups with and without the miss reward coefficient. C sums realized one-step contributions along each arm’s own history, then compares arms. Error bars are paired-block bootstrap 95% intervals for the displayed quantities. Log odds always mean an average of prompt log ratios.

## Design and interpretation

We froze the [protocol and sampling matrix](code/narval/measurement-protocol.md) with the training and scoring code in `aa59b12`. Following the unscored sensitivity checks we committed the [additional paired readout](code/narval/measurement.py) in `a939e21`, also before submission. Twenty new seed blocks paired initialization, prompt indices and draw uniforms across both tasks and arms. Each trajectory followed its own on-policy samples and moments. All 80 ran exactly 600 updates. We used the unmodified [number](narval-anchor.md) and [copy](narval-copy-anchor.md) screens, temperature scales (2.5 and 3), number-only logit adjustment, original rewards and optimizer. Both arms used sampled k3 at κ = 0.1. A kept the original reference. B moved 90% of the penalized competitor’s reference mass to the correct answer, preserving the initial policy and miss reference.

H is correct, F is the penalized competitor and M is the rewarded error. We write x = log(f/h), y = log(m/h) and m for the miss probability. All conditional gradients use ascent signs. The 128 screened evaluation prompts are held out. “Other training” excludes the source and averages 255 prompts. We retain every path and use 100,000 paired whole-block percentile resamples (seed 260123). These intervals describe training randomness conditional on the two fixed tasks. They are descriptive and unadjusted for multiple comparisons. The primary scores use pooled point estimates, without interval gates.

## Five frozen tests [num]

### Earlier information set

[SHARED_PREDICTIONS](../research/grpo-timing-theory/SHARED_PREDICTIONS.md) preceded access to the copy reference-mass results. Scores use A states only, on the scheduled prompt before drawing at 200, 400 and 600. Average prompts first, then checkpoints within block, then 20 blocks. A ratio divides pooled means.

| Test | Number | Copy | Decision |
|---|---:|---:|---|
| R, residual transfer in the fixed Adam metric | 0.694 [0.653, 0.735] | 0.283 [0.214, 0.354] | **Pass**. Copy below 70% of positive number R |
| Q, actual 7H/1M versus 8H held-out change divided by local change | 0.632 [−4.175, 5.900] | 0.573 [0.276, 2.381] | **Fail**. Both local means positive, copy above 80% of number Q |
| Number reference response, fixed positive and absolute adaptive terms larger than absolute residual | Fixed +0.01819, adaptive 0.00145, residual 0.02206 | Outside test | **Fail**. Second condition missed in every block |

| Pooled ratio inputs | Held-out numerator [95% interval] | Local denominator [95% interval] | Other-training ratio | Negative / zero resampled denominators |
|---|---:|---:|---:|---:|
| Number R | 25,592 [22,558, 28,724] | 36,902 [32,609, 41,248] | 0.688 | 0 / 0 |
| Copy R | 10,655 [8,332, 13,225] | 37,708 [33,020, 42,526] | 0.284 | 0 / 0 |
| Number Q | 0.01682 [0.00988, 0.02308] | 0.02661 [−0.00691, 0.06218] | 0.535 | 6,238 / 0 |
| Copy Q | 0.01826 [0.01156, 0.02477] | 0.03185 [0.00601, 0.05866] | 0.663 | 705 / 0 |

**Number Q is unstable.** Its denominator interval spans zero. Negative resampled denominators remain in the intervals. No ratios were undefined. The paired R difference was 0.411 [0.338, 0.481]. The margin 0.70 R_number − R_copy was +0.203 [0.132, 0.269]. Leaving out one block at a time gave R ranges 0.684–0.703 and 0.269–0.302. Raw identity-metric R was 0.756 versus 0.297. Under B, fixed-metric R was 0.689 versus 0.286. The latter comparisons are diagnostic.

### Later information set

[CONVERSION_PREDICTIONS](../research/grpo-timing-theory/CONVERSION_PREDICTIONS.md) followed both historical anchor studies and their retrospective coefficient analysis. These exploratory predictions had separate criteria and used the same fresh A landmarks.

| Test | Number | Copy | Margin, cutoff × number − copy | Decision |
|---|---:|---:|---:|---|
| Raw local squared miss-gradient norm | 2,289.15 | 1,950.74 | 0.85 × number − copy = −4.95 [−326.05, 307.07] | **Fail** |
| Held-out y response to the pure miss reward | 0.01779 | 0.01352 | 0.75 × number − copy = −0.00018 [−0.00777, 0.00754] | **Fail** |

Both point estimates narrowly missed. Copy was 85.22% and 76.00% of number, respectively. Both absolute responses were positive. Neither failure establishes equality. Multiplication by temperature squared gives local norms 14,307 and 17,557, reversing the raw ordering. This removes the explicit derivative scale only. The policies and states still differ.

[All scores](results/narval-measure1/scores.json) · [Ratios with numerator and denominator intervals](results/narval-measure1/transfer_ratios.csv) · [Checkpoint profiles](results/narval-measure1/checkpoint_stats.csv)

## What the projection removes [num]

Let a and b be the source gradients of x and y and l the held-out mean y gradient. With P the reciprocal Adam denominator at zero current input, put λ = (aᵀPb)/(aᵀPa) and e = b − λa. We computed lᵀPb = lᵀPe + λlᵀPa per state before averaging. The following is a descriptive decomposition of the frozen measurements. Its units are gradient products, before multiplying by the learning rate and the reward coefficient.

| Held-out product in A | Number | Copy | Number − copy [95% interval] |
|---|---:|---:|---:|
| Residual, lᵀPe | 25,592 | 10,655 | +14,937 [10,930, 19,030] |
| Aligned, λlᵀPa | 41,944 | 53,318 | −11,374 [−18,782, −4,816] |
| Full, lᵀPb | 67,536 | 63,973 | +3,563 [−3,676, 10,380] |

Local residual norms were similar in magnitude, while the projected cross-prompt product differed strongly. The residual ratio gap already appears on other training prompts. The full product is much closer because the aligned component is larger on copy. The mean projection coefficient λ was 0.585 versus 0.784. Neither a common competitor direction across prompts nor the two-prompt theorem’s slope bounds can be assumed for these neural states. The raw full product was 1,116 versus 640 before Adam scaling. These are distinct metrics.

## What a reward actually changed [num]

For the pure contrast, both branches saw seven correct draws and one miss. We removed only the standardized miss coefficient times the gradient of y. We kept the same KL, samples, flag input, denominator of eight, optimizer state and clock. Q additionally changes a sampled answer and its KL contribution.

| Pure one-step response | Number A [95% interval] | Copy A [95% interval] | Number B | Copy B |
|---|---:|---:|---:|---:|
| Source y | 0.02470 [−0.00759, 0.05439] | 0.03311 [−0.00013, 0.06469] | 0.01653 | 0.06171 |
| Other training y | 0.01564 [0.00861, 0.02277] | 0.01742 [0.01208, 0.02257] | 0.02068 | 0.01931 |
| Held-out y | 0.01779 [0.01120, 0.02422] | 0.01352 [0.00820, 0.01846] | 0.01845 | 0.01551 |
| Held-out m, percentage points | 0.00212 [0.00109, 0.00318] | 0.00315 [0.00154, 0.00487] | 0.00128 | 0.00152 |

The A held-out y contrast was positive in 18/20 number blocks and 17/20 copy blocks. Its paired task difference was +0.00427 [−0.00465, 0.01327]. The corresponding other-training difference was −0.00178 [−0.01098, 0.00747]. The evidence does not locate a clear failure of local learning or generalization. In groups with 6H/1F/1M, the pure held-out effects were smaller at 0.00759 and 0.00631. The production probability contrast has the opposite task ordering from mean y.

**Optimizer split for the pure contrast.** On held-out y the fixed parts were 0.02086 and 0.01980. The two current-denominator terms were −0.00027 and −0.00033 on number, and −0.00070 and −0.00089 on copy. Historical numerator interactions were +0.000008 and −0.000014. The projected step therefore gave 0.02027 versus 0.01819, a difference of 0.00208 [0.00033, 0.00374]. Mean forward residuals were −0.00248 and −0.00467. Copy showed more current-gradient attenuation, but a precise difference in the projected step did not establish a precise difference in the forward effect.

**Competitor controls.** With 7H/1F, changing only the reference at the same A state gave a mean signed input (F,M) of (+0.21653, −0.000227) on number and (+0.08187, −0.000084) on copy. The raw held-out y derivative per unit F input was 1,232 versus 713. Actual mean y responses were +0.01864 versus +0.00476, paired difference +0.01388 [0.00399, 0.02382]. Under B histories the same reference fork gave +0.03502 versus +0.00958. Removing the F reward coefficient alone gave full-minus-deletion input −0.30931 on both tasks and A responses −0.01306 versus −0.01851. Reference restoration and reward suppression have different signs. The reference change also alters H, so this is not a pure F-only intervention.

For the number A reference test the fixed term was +0.018187. Current terms were −0.000979 and −0.000423, momentum +0.000009, signed residual +0.001844. The frozen absolute comparison first combines the two current terms within state and then takes magnitudes separately for current and momentum. Its margin was −0.02061 [−0.02482, −0.01653]. The small signed residual hides substantial cancellation.

[Geometry split](results/narval-measure1/geometry_split.csv) · [Landmark estimates, signs, medians and leave-one-out ranges](results/narval-measure1/landmark_stats.csv) · [All landmarks](results/narval-measure1/landmarks.csv) · [Letter and batching controls](results/narval-measure1/additional_stats.csv)

## All 600 updates [num]

### Opportunities and signed inputs

Each cell follows its own path. We integrated all 45 count probabilities at every actual scheduled source. These are conditional coefficients before multiplication by prompt gradients and optimizer response. Parent samples provide a second, realized measurement.

| Cumulative quantity, A − B | Number [95% interval] | Copy [95% interval] |
|---|---:|---:|
| Expected miss draws | +1.946 [1.607, 2.318] | +1.567 [0.928, 2.205] |
| Actual draws | +2.45 [1.55, 3.40] | +1.45 [0.25, 2.75] |
| Standardized miss reward input | +0.542 [0.447, 0.646] | +0.443 [0.264, 0.622] |
| Net miss input, conditional | +0.518 [0.426, 0.617] | +0.423 [0.252, 0.594] |
| Net miss input, sampled | +0.671 [0.386, 0.976] | +0.431 [0.046, 0.852] |
| Net competitor input, conditional | +0.904 [0.439, 1.369] | −0.146 [−0.657, 0.383] |
| Net competitor input, sampled | +1.034 [0.570, 1.495] | +0.193 [−0.216, 0.606] |

The conditional competitor contrast combined reward −2.675 and KL +3.579 on number, versus −1.340 and +1.194 on copy. The difference of the two net contrasts was +1.050 [0.283, 1.806]. The copy sign remains uncertain. Conditional and sampled estimates have opposite signs on copy. The exposure differences across consecutive 200-step windows were +0.406, +0.531, +1.010 on number and +0.483, +0.411, +0.673 on copy. Groups containing both F and M were more common in number A (1.43 expected versus 0.73 on copy A), with mean standardized miss input per expected draw 0.271 versus 0.290.

### Immediate reward effects and remaining movement

For each realized group with 1–7 M draws we took the identical ordered step after removing only the M reward coefficient. For the other groups this difference is zero. Let I_real be the sum of these one-step differences on the parent path. On held-out prompts, B_real is actual progress minus I_real. It includes ordinary motion under the existing optimizer state, KL, flag reward, the effect of group composition on flag standardization and any earlier miss effects carried in the state. The identity does not erase those earlier effects.

| Cumulative held-out mean y | Number A | Number B | Copy A | Copy B |
|---|---:|---:|---:|---:|
| Realized pure miss contribution | +0.092 | +0.112 | +0.082 | +0.089 |
| Realized remaining movement | −1.516 | −2.519 | −1.316 | −1.861 |
| Observed change | −1.425 | −2.407 | −1.234 | −1.772 |
| Final mean miss probability | 0.1214% | 0.0465% | 0.1586% | 0.0864% |

| Cumulative A − B contrast | Number [95% interval] | Copy [95% interval] |
|---|---:|---:|
| Realized pure I, y | −0.020 [−0.102, 0.054] | −0.007 [−0.061, 0.050] |
| Realized remaining B, y | +1.003 [0.787, 1.220] | +0.545 [0.326, 0.821] |
| Observed progress, y | +0.983 [0.777, 1.198] | +0.538 [0.323, 0.830] |
| Realized pure I, m in percentage points | −0.0108 [−0.0323, 0.0091] | −0.0001 [−0.0183, 0.0174] |
| Observed m difference, percentage points | +0.0749 [0.0546, 0.0968] | +0.0722 [0.0295, 0.1313] |

The log-odds progress advantage was larger on number by 0.445 [0.184, 0.707]. The corresponding difference in probability advantages was only 0.0027 percentage points [−0.0490, 0.0464]. This matters because the event uses mean probability. There were **zero establishments in 80 runs by 600**, including zero stricter events. These data cannot determine what drove the later separation in historical 2,400-step runs.

### Natural-group estimates and uncertainty

A randomized time within each 100-update stratum was shared across the four cells of each block. At those 480 states we enumerated all 45 counts for first-order projected motion, then corrected the estimate with direct backward and exact forwards for all nonmixed groups, 7H/1M, 6H/1F/1M and four draws with replacement from the remaining mixed counts. Each sampled residual receives its proper probability mass. Summing the six estimates times 100 estimates the path’s cumulative conditional effect. This sampling design is independent of training. Results below concern y and sum per-update products.

| Quantity | Number A | Number B | Copy A | Copy B |
|---|---:|---:|---:|---:|
| Conditional I, source | 0.350 | 0.259 | 0.479 | 0.218 |
| Conditional I, other training | 0.090 | 0.072 | 0.075 | 0.100 |
| Conditional I, held out | 0.114 | 0.072 | 0.088 | 0.090 |
| Realized I, source | 0.393 | 0.058 | 0.122 | 0.252 |
| Realized I, other training | 0.082 | 0.103 | 0.101 | 0.084 |
| Realized I, held out | 0.092 | 0.112 | 0.082 | 0.089 |
| First-order only, held out | 0.149 | 0.103 | 0.136 | 0.115 |
| Replace M with H and recompute, held out | 0.098 | 0.090 | 0.126 | 0.095 |

Local and other-training rows sum changes for that update’s designated prompts. Only the fixed held-out panel has a telescoping full trajectory here. The conditional A−B pure y contrast was +0.042 [−0.036, 0.113] and −0.001 [−0.063, 0.056]. The realized and conditional point estimates differ, with overlapping uncertainty. The full first-order calculation alone suggested +0.046 and +0.021. It omits the forward and reconstruction corrections.

At matched randomized times let D = 8m and S = I/D. Summing the exact identity ΔI = mean(S) ΔD + mean(D) ΔS across arms gave the following signed components.

| Held-out y, original − reduced | Number [95% interval] | Copy [95% interval] |
|---|---:|---:|
| Differences in opportunities | +0.047 [0.031, 0.066] | +0.022 [0.008, 0.037] |
| Differences in response per draw | −0.005 [−0.083, 0.062] | −0.023 [−0.078, 0.029] |
| Remaining conditional drift B | +1.061 [−3.923, 5.981] | −0.519 [−3.726, 3.103] |

The response term is imprecise. The conditional remaining drift decomposed in the fixed order into zero-input carryover, KL and flag reward. Their A−B estimates were +1.446, +0.190 and −0.574 on number, versus −0.055, −0.364 and −0.099 on copy. The flag contrast intervals were [−1.105, −0.118] and [−0.425, 0.269]. Carryover and KL were too noisy to separate reliably. In particular the sampled copy B contrast has the opposite sign to the observed remaining movement. Six time points cannot reliably reconstruct a complete drift history. [All components and intervals](results/narval-measure1/total_stats.csv).

**Statistical distinction.** Conditional on each pre-draw state, the realized fork is one draw from the production ordered-group distribution. Its conditional mean is the ordered-group effect. Subtracting those predictable means gives a martingale sum under the sampling model. This is not a statement about unbiasedness given the full future trajectory. The stratified estimator instead targets the sum of count-conditional expectations given the realized path, using canonical group order. Finite-precision reduction order can introduce small differences. Observed minus subsampled expected progress combines training noise and sampling error. The average estimated within-tail sampling SE for cumulative held-out I was 0.0048, 0.0029, 0.0015 and 0.0013 across the four cells. This excludes time-selection uncertainty. All intervals use whole blocks that preserve the shared time selections.

Inputs at every step (external record) · [Full 200-step input profiles](results/narval-measure1/full_input_time.csv) · [All mixed groups](results/narval-measure1/realized_mixed.csv) · [Randomized estimates](results/narval-measure1/natural.csv) · [Randomized time profiles](results/narval-measure1/epoch_stats.csv) · [Per-block totals](results/narval-measure1/totals.csv) · [Pooled rates](results/narval-measure1/pooled_rates.csv) · [Opportunity split](results/narval-measure1/split_stats.csv) · [Estimator checks](results/narval-measure1/estimator_checks.csv)

## Verification, precision and limits

**Independent historical check.** [Tagged-draw replay](code/narval/measure_history.py) used the two verified historical archives. It conditioned on one designated F or M draw and enumerated the other seven rewards independently of the theory implementation. We also recomputed sampled gradients directly from all recorded actions and normalized the historical reference probes by the signed F coefficient before averaging. Across 160 histories the A−B net F inputs were +1.491 and −0.506 conditionally, +1.471 and −0.211 realized. Standardized miss inputs were +0.465 and +0.520 and net miss inputs +0.444 and +0.497. The normalized reference derivatives were 1,240.895 and 722.512. All substantive results agreed with [EVIDENCE](../research/grpo-timing-theory/EVIDENCE.md) to reported precision. The historical between-task difference in net F input (+1.997) splits into +2.438 from the changed reference, −0.012 from the current policy term and −0.430 from standardized reward. Historical task blocks were independent, unlike the paired fresh study. Historical output (external record).

**Unscored checks.** The [CPU tests](code/narval/test_measurement.py) checked 6,561 ordered groups, optimizer signs and bias correction against PyTorch, tail sampling, additive identities and fork restoration. Both GPU dry runs reproduced 200-step no-probe histories, final parameters and moments bitwise. At the saved landmarks, we also evaluated the identical parameter displacements using a backbone cast from BF16 to FP32, without retraining. This changes arithmetic precision, not the quantized source weights.

| Unscored pure held-out y response | BF16 panel of 128 | BF16 chunks of 4 | FP32 chunks of 4 | FP32 derivative |
|---|---:|---:|---:|---:|
| Number | +0.06479 | −0.00858 | +0.02345 | +0.02337 |
| Copy | +0.00984 | +0.02527 | +0.00634 | +0.00633 |

**Precision affects interpretation.** In the 60 scored A landmarks per task, changing only the held-out batch layout reversed the pure contrast’s sign 16 times on number and 23 on copy. The mean absolute differences were 0.02558 and 0.02387. Mean chunk-four effects were +0.01977 and +0.01620. We kept the full production panel for all scores. The dry controls at half and quarter steps did not show a clean quadratic residual decrease. Residuals include BF16 numerical behavior and cannot be labeled curvature alone. FP32 here is a two-state diagnostic, not a correction of the scored experiment.

Over 720 fixed and randomized states, the largest normalized split error was 5.64×10⁻¹⁶ against the 10⁻¹⁰ tolerance. The maximum direct-versus-reconstructed parameter gradient relative error reached 8.40%. The largest absolute difference in the corresponding projected step was 0.01071. The largest projected discrepancy between actual FP32 and shadow FP64 parameter displacement was 4.79×10⁻⁷. These discrepancies are distinct from BF16 forward residuals. Every exact response used direct backward. Only the enumerated first-order baseline used reconstructed gradients, with the stratified correction described above.

**Replay portability.** The first local analysis stopped at a bitwise comparison of NumPy probability powers. Across 480 states, relative discrepancies were at most 3.34×10⁻¹⁶ for probabilities and 2.23×10⁻¹⁶ for quadrature weights. All sampled count indices matched, as did KL coefficients. We changed the cross-host check to 10⁻¹⁵ relative tolerance with zero absolute tolerance and used the archived Narval weights. No training, sampling, gates or endpoints changed. The submitted analysis hashes remain pinned in the replay script.

**Allocation and records.** Narval GPU arrays [job] (dry), [job] (precision) and [job] (scored) and CPU collector [job] completed without retries. The scored runs used 26.438 A100 2g.10gb slice-hours. Including calibration, GPU time was **26.861** versus **41.461** for the preceding copy study. Peak scored allocation was 4.89 GB per slice. The 683 realized-only states took 1.50 slice-hours, around 7.89 seconds each. Ten more mixed groups overlapped scheduled probes. The 480 randomized probes including gradient work took 10.73 slice-hours. The realized estimator was inexpensive and complementary. It cannot supply the conditional composition or counterfactual opportunity split.

We checked 48,000 parent records, 384,000 draws, 240 landmarks, 480 random states, 693 realized mixed groups and both original prompt panels. The 1,403 distinct pre-update states and 80 base snapshots occupy about 26 GB in `/path/to/workspace/grpo-timing/measure1`. The raw measurement archive (external record) is local and under `/path/to/workspace/grpo-timing/measure1`. Its SHA-256 (external record) is `d9a3046a841907b801a828f1c6e1c164b4637e9f5ac8e639b2619e59ae23aff5`. It contains branch records and snapshot links. Optimizer snapshots themselves remain on cluster scratch, which is temporary storage. Both original prediction hashes were checked again after analysis.

[Parent outcomes](results/narval-measure1/parents.csv) · Branch/readout table (external record) · Numerical checks and snapshot paths (external record) · Dry runs (external record) · Number precision (external record) · Copy precision (external record) · [Batch readouts](results/narval-measure1/batch_checks.csv) · [Signed subsample](results/narval-measure1/signed_targets.csv) · Performance (external record)

## Reproduce locally

From the project root, with the existing archives, Python environment and checksums in place, run the commands below. The [analysis](code/narval/summarize_measure.py) scores both prediction sets. [Additional checks](code/narval/measure_checks.py) recompute R, Q and realized effects from the raw records. The [figure and export](code/narval/measure_report.py) compute the aligned component per state and write branch-level data. The full archive retains the sampled count multiplicities and 45-state first-order arrays. The flat export repeats count weights for each applicable branch and readout. Use the specified paired differences before aggregation.

```sh
export PYTHONPATH=audit/code/narval MPLBACKEND=Agg
O=audit/results/narval-measure1
.venv/bin/python -B audit/code/narval/test_measurement.py
.venv/bin/python -B audit/code/narval/measure_history.py
.venv/bin/python -B audit/code/narval/summarize_measure.py "$O/dry/dry.tar" --technical
.venv/bin/python -B audit/code/narval/summarize_measure.py "$O/measure.tar"
.venv/bin/python -B audit/code/narval/measure_checks.py
.venv/bin/python -B audit/code/narval/measure_report.py
```

## What the study resolves

The projected transfer deficit is measurable, and it already appears across training prompts. However, the full miss update retains a strong competitor-aligned component on copy. On both tasks the rewarded error gains from an isolated miss reward while losing ground overall. The cleaner task difference is the response to restoring competitor reference mass at a common state. Differences in the input size contribute to this contrast. The six sampled times do not resolve the entire remaining drift into optimizer carryover, KL and flag suppression with useful precision. Earlier miss rewards may affect that drift via the subsequent policy and moments. Neither these local forks nor the finite horizon identify a long-run causal share.
