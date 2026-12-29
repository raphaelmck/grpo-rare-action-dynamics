# 04 · Numerical sensitivity assessment (BF16 batching, precision, estimator choice)

**Sources.**
- `audit/narval-precision-replay.md`;
- `audit/results/narval-measure1/precision.csv` (1,403 rows: 720 landmark or randomized states with gradient checks, plus mixed forks);
- `audit/results/narval-measure1/dry/precision-{0,2}.json` (the two unscored FP32 states);
- the measurement archive;
- manuscript App. C ("Production arithmetic and sensitivity").

## 1. What varies, and by how much

| Quantity | Sensitivity | Source |
|---|---|---|
| Parameter gradient, reconstruction vs. direct backward | relative error median 2.25%, max 8.4% (720 states) | `precision.csv: grad_rel` |
| Projected AdamW step, FP32 vs. FP64 shadow | ≤ 4.8·10⁻⁷ | `step_proj` |
| Pure 7H/1M held-out forward contrast, rebatched from 128 to chunks of 4 (60 A states per task) | mean \|change\| .0256 (number), .0239 (copy); sign reversals 16/60 and 23/60 | archive; manuscript |
| Reference 7H/1F forward contrast, rebatched | mean \|change\| .0226 and .0211; sign reversals 19/60 and 20/60 | archive |
| Forward vs. first-order projection, pure contrast | mean \|difference\| ≈ .019 and .018 | archive |
| FP32 forward vs. FP32 derivative (2 states) | .02345 vs. .02337; .00634 vs. .00633, so within 0.4% | `dry/precision-*.json` |
| Production BF16 forward vs. FP32 (same 2 states) | .06479 vs. .02345 (×2.8); .00984 vs. .00634 (×1.55) | same |
| BF16 chunked forward, max-number state | −.0086, opposite sign to FP32 +.0235 | `bf16_chunk[1]` vs. `fp32_chunk[1]` |
| Largest per-prompt log-odds change from batch layout | 1.11 (number), 1.33 (copy) | `bf16_max_gap_by_batch` |

The landmark pure contrast has a per-state mean of about .018 in production. Its *numerical* noise has an SD of about .03 (SD of the rebatching gap: .033 number, .029 copy). The block-mean standard errors of the production mean are .0034 and .0027. Averaging over 60 states shrinks the noise, but bias does not average away: production forwards sit about 12–26% below the projection on average.

## 2. What survives

| Claim | Status | Why |
|---|---|---|
| Trajectory-level Δy, Δm, Δx and establishment times | **Robust** | These are cumulative parameter changes evaluated once per update. The training gradients use the same arithmetic in every arm. Per-step layout noise in the *readout* does not accumulate into the trajectory, and the parent histories replay bitwise. One residual risk remains for event *timing*. Per-prompt layout gaps reach 1.1–1.3 log-odds, so a streak hovering near .10 could start or break a few updates earlier or later under another layout. I did not quantify how much the panel mean moves near the threshold. The switch protocol's dual-convention event check is the right control. Historical events were confirmed identically from the FP32 panel and the logged means. |
| Exposure E, W, net coefficients | **Robust** | Computed from logged training probabilities and the count enumeration, not from forward differences. |
| R and the geometry split | **Robust to layout** | Built from gradient products. Reconstruction error (median 2%) is small against the R difference of .41 [.34, .48]. |
| Q | **Not robust** | A ratio of forward differences whose local denominator interval spans zero. |
| Adaptive vs. residual reference test | **Partly an arithmetic artifact** | The "forward residual" it compares against has noise comparable to its size. |
| Pure-test and norm-test margins | **Uninformative** | Margin intervals are centered on zero. |
| Realized immediate contributions ΣX (headline of §4) | **Noise-dominated per fork**; the mean is biased low by up to about 20% | The sum of 693 BF16 forward differences, each carrying about .03 of noise. |
| Conditional first-order immediate contributions | **Robust** (my re-analysis) | Linear in reconstructed gradients (error ≤ 8%). Agrees with FP32 forward to 0.4% where checked. |

## 3. Trajectory-level vs. one-step

The BF16 problem is confined to **one-step forward-difference readouts**. It does not touch training trajectories. Each training step's arithmetic is deterministic and replayed bitwise, and both arms of a pair use the same arithmetic. The paper's statement "Separate higher-precision checks do not enter these decisions" is procedurally correct for the frozen scores. Scientifically, though, the paper should not present as findings the one-step forward-difference results whose sign it cannot trust at the state level:
- the realized immediate A − B contrasts;
- the adaptive-term test;
- Q.

The choice of estimator matters for the headline: see `02-measurement-identification.md` §2. Below is the immediate A − B effect on held-out y under each estimator (number; copy):

| Estimator | Number | Copy |
|---|---|---|
| Realized, BF16 forward differences (manuscript headline) | −.020 [−.102, .054] | −.007 [−.061, .050] |
| Conditional, BF16 forward differences | +.042 [−.036, .113] | −.001 [−.063, .056] |
| Conditional, first-order projection | +.046 [+.036, +.058] | +.021 [+.002, +.038] |

The most precise estimator, and the one closest to FP32 truth where checked, resolves a positive A − B immediate effect on both tasks. **The abstract's "with no resolved increase in the immediate contribution of error rewards" is therefore a statement about a noisy estimator, not about the estimand.**

## 4. Recommendations

1. **Report the first-order conditional estimates as the primary measure of immediate effects.** Use forward differences as a robustness check, not the reverse. The FP32 evidence supports this.
2. **Recompute the realized X_t in first order.** The 693 fork states are snapshotted, so one backward pass per state is needed and no training.
3. **For any future forward-difference measurement,** evaluate in FP32 on an FP32-cast backbone, or in a fixed batch layout matched between branches, and report the layout-induced SD next to every effect.
4. **Present the layout-sensitivity numbers in the main text,** not only in App. C. The current main text ("Precision matters", one paragraph) understates the size of the problem relative to the effects being reported.
