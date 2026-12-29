# Does sampled k3 accelerate a rewarded error in Qwen3-1.7B?

**Exploratory GPU pilot [num], December 19, 2026.** The predicted acceleration did not appear by 2,400 updates. With a penalized competitor, raising κ from zero to 0.1 increased expected exposure to the rewarded error in all four seeds. None of those runs reached sustained 10% probability. With a neutral competitor, all runs reached the threshold, and κ = 0.1 delayed it by 30 to 473 updates in matched comparisons.

## Design

The [protocol](code/narval/pilot-protocol.md) and training code were committed locally as `9d8a517` before submission. Four seeds each ran all six conditions. We reused the [calibration split](narval-calibration.md) and temperature 2.5. Each prompt asks for the largest of three numbers, with responses constrained to A, B or C. The largest earns 0, the runner-up earns −1.7 or 0, and the smallest earns +0.3. “Miss” means selecting the smallest. The grading rule is fixed and synthetic. The 128 evaluation prompts were selected using frozen model outputs and held out of training.

One group of eight samples per update, 2,400 updates per run. Discovery is the first positive-advantage miss. Establishment is the twentieth consecutive post-update evaluation at or above 10% mean miss probability. We kept training through the full horizon. Times for non-events are capped at 2,400.

## Results [num]

| Runner-up | κ | Discovered | Established | Mean capped updates | Final miss | Final correct |
|---|---:|---:|---:|---:|---:|---:|
| Penalized | 0 | 4/4 | 0/4 | 2,400 | 0.00089% | 99.50% |
| Penalized | 0.001 | 3/4 | 0/4 | 2,400 | 0.00248% | 99.97% |
| Penalized | 0.1 | 4/4 | 0/4 | 2,400 | 0.02536% | 99.69% |
| Neutral | 0 | 4/4 | 4/4 | 303.75 | 99.99% | 0.004% |
| Neutral | 0.001 | 4/4 | 4/4 | 413.00 | 99.41% | 0.033% |
| Neutral | 0.1 | 4/4 | 4/4 | 482.50 | 95.35% | 2.50% |

The planned interaction was +178.75 updates (paired percentile bootstrap 95% interval +48 to +371.25, enumerating all 256 ordered seed resamples). The entire difference came from slower establishment in neutral runs. The penalized time saving was zero for every seed because every time hit the cap. A degenerate bootstrap interval for that contrast reflects censoring. Timing beyond the horizon is unresolved. Four seeds on one task give limited precision.

| Seed | Neutral discovery at every κ | Neutral establishment at κ = 0 | At 0.001 | At 0.1 | Delay at 0.1 versus 0 |
|---|---:|---:|---:|---:|---:|
| 71001 | 191 | 311 | 704 | 784 | 473 |
| 71011 | 68 | 291 | 304 | 321 | 30 |
| 71021 | 71 | 342 | 367 | 408 | 66 |
| 71031 | 133 | 271 | 277 | 417 | 146 |

In the neutral arm, all rewards are equal before the first miss, and the policy starts at its KL reference. The paired runs had the same discovery update for every κ. The delay therefore arose after the first rewarded sample, including its update.

In the penalized arm 11 of 12 runs discovered a miss. Summing eight times the pre-update miss probability on each sampled training prompt gives 1.64, 1.62 and 4.32 expected missed draws per run in increasing κ order. Observed means were 1.75, 1.50 and 4.50 out of 19,200 draws. At κ = 0.1 the final mean miss probability was 28.6 times the zero-KL value, still below the initial 0.098% evaluation mean. The pilot distinguishes rare exposure from sustained growth. It cannot establish long-run prevention or identify a causal pathway through individual gradient terms.

![Evaluation trajectories for all seeds](results/narval-pilot1/trajectories.png)

## Answer-position diagnostic added during the run [num]

A fixed letter succeeds on roughly one third of this balanced panel by chance. Seed 71001 with neutral rewards and zero KL put 99.9% on A at update 400. To check whether the model later selected the smallest number across positions, we measured miss probability separately when that number was A, B or C. All 12 neutral runs exceeded 90% in every position at the final evaluation. The timing of the initial 10% crossing is sensitive to temporary letter preferences.

A stricter exploratory clock required at least 50% miss probability in each position for 20 updates. At κ = 0 the four neutral confirmation times were 669, 772, 818 and 509. At κ = 0.1 they were 1,345, 846, 959 and 903. The direction of the neutral delay persisted in all four seeds.

## Reproduction and checks

Narval array `[job]` ran all 24 tasks to successful completion, consuming 11.10 A100 2g.10gb slice-hours. The last four pending requests had their wall limit reduced from 60 to 40 minutes. Full checkpoints, logs, model metadata and frozen prompts are in `/path/to/workspace/grpo-timing/pilot1` and its parent. The downloaded archive (external record) SHA-256 is `ae3b553037fc4441b18b180a128afaf26d92b643ef8d4088ae7e594ce903dfca`.

All 24 reference files matched byte for byte. The local replay verified all 57,600 scheduled prompts and 460,800 draws, recomputed the standardized advantages, and checked evaluation means against the per-prompt probability tensors. It also checked pre-discovery KL in neutral runs. The trainer checked a subset of logit gradients against the explicit formula. The replay uses recorded training probabilities, so it does not independently recompute transformer gradients.

Run [collect_pilot.py](code/narval/collect_pilot.py) in the remote pilot directory with the Narval environment to rebuild the archive. From the local project root, run the following command to reproduce the [seed outcomes](results/narval-pilot1/seeds.csv), [condition outcomes](results/narval-pilot1/conditions.csv), [paired contrasts](results/narval-pilot1/contrasts.csv) and figure.

```bash
.venv/bin/python audit/code/narval/summarize_pilot.py audit/results/narval-pilot1/pilot-data.tar.gz
```

**Next decision.** An identical larger sweep risks repeating the empty penalized window. A targeted follow-up could vary initial missed-answer frequency with the competitor penalty fixed and test whether a range exists in which some penalized runs establish. Freeze the range-selection rule and use fresh seeds for any subsequent timing comparison.
