# Delayed-bonus sorting study · decision brief

27 December 2026 UTC. [num] Known-history assessment and proposed continuation only. **No continuation training has occurred.** No historical forecast was rescored. The current scientific outputs remain in private Trillium home storage.

Proposed protocol and analysis (external record) · Discovery mathematics, censoring and power (external record) · Implementation, recovery and budget (external record) · CPU endpoint fixtures (external record)

## Recommendation

There is sufficient inherited separation to justify a prospective test. Use all 30 neutral triplets, one common original reference at κ=.1, fresh AdamW, matched fresh streams and 2,400 updates. The primary paired contrast is A0−P0 in the increase of time-average held-out omission probability over each parent's own starting level. The proposed forecast is positive direction across seed blocks. A frozen policy has zero growth by definition. Report the unadjusted total, a separate five-point scale benchmark and both absolute levels. A small direction win would leave the practical claim open.

The starting advantage is real on the training prompts as well as held-out prompts. Higher M coexists with still greater relative preservation of F. Under a strictly frozen sampler, first positive M is substantially earlier for A0. Under zero KL most trajectories instead encounter a mixed H/F group before any positive M. Under common sampled k3 even a homogeneous group can change the policy. None of the discovery calculations measures later susceptibility. The bonus-versus-no-bonus interaction would require contemporaneous neutral controls.

## Main results

At updates 120, 300 and 600 the A0−P0 mean displayed log M/H differences are +.302, +.845 and +1.298 with 22, 27 and 29 positive pairs out of 30. The paired change from 300 to 600 is +.453 [.106, .816]. Absolute M differences are +.0171, +.0195 and +.0289 percentage points. The change in this absolute gap after 300 is +.00936 points [−.00141, .02085]. The direction persists. Evidence for widening depends on scale.

At update 600, the batch-one training readout gives the following. All 90 final adapters restored with correct fingerprints and reproduced the complete held-out H100 panel exactly. M is the omission, H the correct answer and F the inversion.

| History | Mean M on train | Mean M on test | Positive M per frozen group | Median waiting updates | Discovered by 300 | By 2,400 |
|---|---:|---:|---:|---:|---:|---:|
| A0 | .05924% | .04495% | .47075% | 165 | 68.56% | 99.21% |
| B0 | .02950% | .01759% | .23231% | 407 | 41.98% | 92.31% |
| P0 | .02853% | .01609% | .22439% | 383 | 43.02% | 95.31% |

The training A0−P0 log M/H difference is +1.259 [.972, 1.551] and the log M/F difference is −.111 [−.167, −.057]. On the training panel absolute M increases in 26 of 30 seed pairs and 253 of 256 prompt means averaged over seeds. The corresponding test counts are 28 of 30 and 128 of 128. These are descriptive prompt counts. Using the full frozen mixture, discovery by 300 has a +25.54 point gap [18.72, 32.27], shrinking to +3.90 points [1.90, 6.14] at 2,400. Intervals are pointwise whole-block percentile intervals.

## Private result index

Under /path/to/workspace/grpo-timing/sort5a-delay on Trillium, read README.md first. Verify private.sha256 from that directory. Its 304-file manifest has digest 607d557c0a9edd0d2719124b8981478f96dd50fdf12c4316c9172e2c07e64674.

| File relative to that directory | Contents |
|---|---|
| archive/assessment/states.md | All six metrics, all three contrasts, 95% paired intervals, sign counts, prompt and seed distributions. Separate training samples, training windows, complete training readout and test panels |
| archive/changes/changes.csv | Paired changes between landmarks and sign transitions |
| archive/assessment/discovery.md | Per-update probabilities for all three events, waiting-time quantiles, budgets, paired intervals and zero-KL competing first events |
| archive/assessment/planning.md | Historical control scales, joint censoring, power scenarios |
| archive/assessment/sign-scale.csv | Sensitivity to historical empirical distributions |
| archive/assessment/tails.csv | Within-block variation across prompts |
| archive/crosscheck | CPU approximation and hardware checks, superseded by H100 for primary estimates |

The original complete-v1 and analysis-v1 private manifests verified before and after the readout, including all 150 final adapters. No raw scientific files were moved off Trillium. Access remains subject to cluster retention. The separate H100 inference job consumed 671 seconds (0.1864 h) out of 3,600 authorized. No optimizer or update was run. A CPU check encountered a checksum glob covering a cache directory after all files were written. All 90 hashes and the exact file set verified separately before analysis. The CPU analysis was rerun successfully. The H100 readout passed directly.

## Reproducibility

The files here mirror the analysis logic. Exact staged job wrappers and input manifests are preserved privately. state.py reads known histories, read_cpu.py and read_h100.py restore adapters for inference, discovery.py and hardware.py evaluate frozen probabilities, and planning.py and sign_scale.py compute design sensitivity. report.py and report_h100.py format the distinct hardware tables. The scientific training code is unchanged. The new inventory is proposed, not released.

Only synthetic checks are needed locally. From this directory use the project environment to run `python -B endpoint.py` and `python -B discovery.py` with no arguments. The mathematical checks do not read model data. No claim of novelty is made.
