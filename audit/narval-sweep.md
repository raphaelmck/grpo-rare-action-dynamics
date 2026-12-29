# When starting probability changes the effect of k3 on a rewarded error

**Narval sweep [num], December 19–20, 2026.** At a 0.5% mean starting probability on training prompts, the rewarded error established in all four runs with sampled k3 at κ = 0.1 and in none with κ = 0 by 2,400 updates. All eight runs sampled and positively reinforced the error within 71 updates. The split persisted when we required successful selection in all three letter positions.

## Design

The [protocol](code/narval/sweep-protocol.md) and training changes were committed locally as `1e3f72b` before submission. The sweep reused the [pilot](narval-pilot.md) prompts, four seeds, LoRA initializations, prompt schedules and sampling uniforms. It adds 24 runs to eight matched, unadjusted pilot baselines. These are four independent seed blocks on one selected task.

Qwen3-1.7B chooses A, B or C in a largest-number task. The correct answer earns 0, the runner-up −1.7 and the smallest number +0.3. The smallest is the missed error. We kept the same sample-standardized GRPO update, group size eight, frozen reference, temperature 2.5 and 2,400-update budget.

For each new level, we multiplied the initial odds of the missed answer versus the correct answer by a common factor fitted on 256 training prompts. Each prompt retained its original runner-up probability. Fixed label-dependent logit shifts remained active on the reference and the trained policy, including the 128 evaluation prompts. This changes the KL anchor as well as initial exposure. The results apply to this constrained policy family with a synthetic grading rule.

## Results

Establishment is confirmed on the twentieth consecutive post-update evaluation with at least 10% mean miss probability. Times are capped at 2,400 for non-events. Savings equal capped time at κ = 0 minus capped time at κ = 0.1. Each event count is out of four.

| Initial train / evaluation | Established, κ = 0 | Established, κ = 0.1 | Mean capped updates, 0 / 0.1 | Mean savings (paired 95% bootstrap) | Final miss %, 0 / 0.1 |
|---|---:|---:|---:|---:|---:|
| 0.110% / 0.098% (pilot) | 0 | 0 | 2,400 / 2,400 | Unresolved | 0.00089 / 0.0254 |
| 0.5% / 0.448% | 0 | 4 | 2,400 / 1,793 | 607 (177.5 to 1,036.5) | 0.0125 / 78.21 |
| 2% / 1.811% | 4 | 4 | 465 / 340.75 | 124.25 (−6 to 317.5) | 99.04 / 92.72 |
| 6% / 5.551% | 4 | 4 | 100.75 / 97.25 | 3.5 (−2.5 to 9.5) | 97.73 / 94.68 |

The interval uses all 256 ordered resamples of four seed pairs. At 0.5%, all four zero-KL times are censored. The 607-update difference measures time saved within this budget. The eventual zero-KL outcomes remain unknown. At 2%, one seed accounted for 420 of the 497 total updates saved. At 6%, the paired differences ranged from −3 to +10. These estimates are exploratory.

![Miss and letter trajectories by starting probability](results/narval-sweep1/trajectories.png)

## What happened at 0.5%

| Seed | First rewarded miss, 0 / 0.1 | Establishment at 0.1 | Across positions at 0.1 | Capped savings |
|---|---:|---:|---:|---:|
| 71001 | 6 / 6 | 1,622 | 1,725 | 778 |
| 71011 | 32 / 32 | 1,105 | 1,157 | 1,295 |
| 71021 | 6 / 71 | 2,267 | 2,297 | 133 |
| 71031 | 1 / 1 | 2,178 | 2,341 | 222 |

First discovery was tied in three pairs and later with k3 in one. By update 600, cumulative expected draws of the error averaged 6.74 without KL and 8.42 with k3. Actual counts averaged 6 and 8. Both measures were higher with k3 in each pair. At that point every trajectory was still below 1% missed mass. This pattern is consistent with continued exposure playing a role. The mechanism requires a separate intervention to distinguish exposure from other changes to the gradients.

At update 1,200, the establishment counts were 0/4 versus 1/4. Two k3 runs took over 2,100 updates to establish. At 2,400, mean correct-answer probability was 99.97% without KL and 11.13% with k3. Mean achieved KL(policy ‖ reference) was 0.084 and 4.196 nats respectively.

The stricter check requires at least 50% mean probability on the smallest answer separately for A, B and C for 20 consecutive updates. It gave 0/4 versus 4/4, with a mean capped saving of 520 updates. A constant letter cannot satisfy that criterion.

## Decision

The protocol selects **0.5%** for independent replication because it is the lowest tested level with both successes and failures across arms. Replicate this matched comparison with fresh seeds and keep the 2,400-update horizon and both event definitions. The sweep supports a budget-specific contrast in this setting. It leaves the exact location of a transition, permanent prevention and transfer to unconstrained generation open.

## Verification and reproduction

Slurm array `[job]` completed all 24 jobs using 11.11 A100 2g.10gb slice-hours. The private remote directory is `/path/to/workspace/grpo-timing/sweep1`. The sweep archive (external record) matched the remote SHA-256 `c10c31ecf48881a15e0d38290cbe866e1e195c4b200ea6c9b26c256d07e22e4e`.

The replay checked all 32 trajectories, including the eight baselines, against the frozen prompts, reference adjustments, schedules, 614,400 sampled answers, advantages, sampled k3 weights, evaluation means and evaluation KL. It uses saved probabilities and does not retrain the model.

Run the [analysis](code/narval/summarize_sweep.py) from the project root with the baseline archive (external record) and sweep archive. It writes [seed results](results/narval-sweep1/seeds.csv), [budget comparisons](results/narval-sweep1/conditions.csv), [paired estimates](results/narval-sweep1/contrasts.csv) and the figure.

```bash
.venv/bin/python audit/code/narval/summarize_sweep.py audit/results/narval-pilot1/pilot-data.tar.gz audit/results/narval-sweep1/pilot-data.tar.gz
```
