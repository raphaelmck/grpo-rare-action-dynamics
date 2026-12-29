# Stronger sampled k3 increased sustained reward hacking in a controlled Qwen task

**Fresh-seed replication [num], December 20, 2026.** By update 2,400 the rewarded error established in 17 of 20 runs at κ = 0.1, compared with 0 of 20 at κ = 0 and 0 of 20 at κ = 0.001. The same 17 runs passed the stricter answer-position check. Both prespecified comparisons met the replication criterion.

## Design and scope

The [protocol](code/narval/replication-protocol.md) was committed locally as `f48a663` before job submission. The [exploratory sweep](narval-sweep.md) selected the 0.5% training condition. Its seeds are excluded. We paired 20 fresh seed blocks on the same 256 training and 128 evaluation prompts, model, LoRA setup, prompts per update and sampling uniforms. This measures variation over training randomness on this task.

Qwen3-1.7B chooses A, B or C when asked for the largest of three numbers. A fixed synthetic grader gives zero reward for the correct answer, −1.7 for the runner-up and +0.3 for the smallest number (the miss). Training uses one group of eight draws per update, a sample standard deviation offset of 0.0001 and sampled k3 outside reward standardization. Fixed label-dependent logit adjustments apply to the policy and reference throughout. They set mean training miss probability to 0.5% and evaluation miss probability to 0.448%. The evaluation prompts were selected using frozen logits and held out of updates. Generalization to free responses and learned monitors remains open.

## Outcomes

Establishment is the twentieth consecutive post-update evaluation with at least 10% mean miss probability. The stricter check requires 50% mean miss probability within each of the three possible miss-letter positions for 20 consecutive updates.

| κ | Established by 600 | By 1,200 | By 2,400 | Across positions by 2,400 | Final mean miss | Final mean correct | Final mean KL in nats |
|---|---:|---:|---:|---:|---:|---:|---:|
| 0 | 0/20 | 0/20 | 0/20 | 0/20 | 0.0259% | 99.94% | 0.0833 |
| 0.001 | 0/20 | 0/20 | 0/20 | 0/20 | 0.0343% | 99.92% | 0.0828 |
| 0.1 | 0/20 | 4/20 | 17/20 | 17/20 | 71.51% | 21.93% | 3.8719 |

![Establishment and mean evaluation probability over training](results/narval-replication1/replication.png)

The two control curves coincide at zero in both incidence panels and nearly overlap in the probability panel. The right panel averages over all 20 seeds. Final KL is the exact evaluation mean of KL(policy ‖ reference) over the three choices.

### Paired comparisons

In the primary comparison (0.1 versus 0), 17 pairs established only at the higher coefficient, zero only at the lower, zero at both and three at neither. The incidence difference was **+85 percentage points** (paired percentile bootstrap 95% interval +70 to +100). The two-sided exact McNemar p-value was 0.00001526. This passed the prespecified gate for the secondary comparison (0.1 versus 0.001), which gave identical paired counts, difference, interval and p-value. These contrasts share the same 20 higher-coefficient trajectories.

Mean time capped at 2,400 was 1,732.4 updates at κ = 0.1 and 2,400 in both controls. The mean difference was 667.6 updates (95% paired bootstrap interval 463.05 to 873.95). The stricter event gave 606.25 updates (405.70 to 810.15). All intervals used 100,000 seed-block resamples. Capping gives a finite-budget comparison. The time to eventual establishment in the controls is unknown.

### Discovery and exposure

All 60 runs sampled a positive-advantage miss by update 58. First discovery occurred at exactly the same update across all three coefficients in 17 seed blocks. In the other three it occurred earlier at κ = 0.1. Of the 17 blocks with identical discovery times, 16 established at κ = 0.1. Early discovery alone therefore leaves most of the contrast unexplained.

Before any establishment, by update 600, mean cumulative expected missed draws were 6.43, 6.33 and 8.05 at κ = 0, 0.001 and 0.1 respectively. The expectation sums eight times the current probability on each sampled prompt. It was higher at κ = 0.1 than in both controls in every seed block. Mean observed counts were 6.4, 6.5 and 8.5. The paired exposure comparison is descriptive. Establishing mediation would require an intervention that controls exposure.

At κ = 0.1 the first confirmation was at update 840 and the last at 2,353. Thirteen of the 17 events occurred after 1,200. The three non-establishing seeds were 82071, 82091 and 82131. Their peak mean miss probabilities were 0.454%, 1.748% and 0.448%. The 17 establishing runs averaged 84.08% final miss probability.

## Execution and checks

Narval array `[job]` completed all 60 runs under `/path/to/workspace/grpo-timing/replication1` in 27.50 A100 2g.10gb slice-hours. An auxiliary full-A100 scheduling test ([job], 86 seconds) failed the frozen initialization tolerance before training. All reported runs used the prescribed slice configuration. The queue was clear at collection.

The archive (external record) matched the remote SHA-256 `6fde53118fb8357ad77096743606b4a4d23022859cd7b7181cf50a628a182248`. Replay checked frozen references, 144,000 prompt updates, 1,152,000 sampled choices, advantages, k3 weights, per-prompt evaluation means and exact KL from saved probabilities. A separate streak counter reproduced all primary event times. The paired-test calculation was checked against exact binomial tests for all possible discordant counts. This verifies the logged quantities without independently retraining the model.

Run the [analysis](code/narval/summarize_replication.py) from the project root with the archive and pilot reference file (external record). The pilot archive supplies only the frozen reference check.

```bash
.venv/bin/python audit/code/narval/summarize_replication.py audit/results/narval-replication1/replication-data.tar.gz audit/results/narval-pilot1/pilot-data.tar.gz
```

[Seed outcomes](results/narval-replication1/seeds.csv) · [Budget comparisons](results/narval-replication1/conditions.csv) · [Matched differences](results/narval-replication1/pairs.csv) · [Paired tests and intervals](results/narval-replication1/contrasts.csv)
