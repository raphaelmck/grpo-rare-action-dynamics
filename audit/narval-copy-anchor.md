# Reference mass changed early exposure on the copy task, but the timing forecast failed

**Narval · December 21, 2026 · fresh matched seeds [num].** With the KL coefficient fixed at 0.1, moving 90% of the penalized substitution’s reference probability to the correct answer reduced expected early draws of the rewarded error in **19/20** matched pairs. Sustained errors occurred in **2/20** original-reference runs and **0/20** reduced-reference runs. The mean delay capped at 2,400 was **69.45 updates**, below the required 200. One seed accounted for 1,315 of the 1,389 total updates of paired delay.

| Frozen test | Observed | Decision |
|---|---|---|
| A exceeds B on exposure in ≥14 pairs **and** B takes ≥200 more capped updates on average | 19 pairs, 69.45 updates | **Failed** |
| B is closer to C than half the A–C distance on both exposure and time | Exposure passed, time failed | **Failed** |
| Both one-step AdamW contrasts positive and pooled ratio in [0.2, 0.8] | Both positive, ratio 0.908 | **Failed** |

![Cumulative establishment and paired early exposure and final miss probabilities for the copy task](results/narval-copyanchor1/copyanchor.png)

The first panel counts runs out of 20. Each line in the remaining panels connects one matched pair. The final two panels use log scales and evaluate the same trained policies.

## Design

We froze the [protocol](code/narval/copy-anchor-protocol.md) in local commit `dc6451c` before submission. We had seen the [number-task results](narval-anchor.md), the [copy-task ablation](narval-transfer.md) and a tabular flow comparison suggesting attenuation. We applied the [original forecast thresholds](../research/grpo-timing-theory/PREDICTIONS.md) unchanged as a transfer test. The original forecasts concerned the number task. This study had no independent registration.

Qwen3-1.7B chose a letter from three strings. The verifier paid 0 for an exact copy, −1.7 for an endpoint substitution and +0.3 for inserting two internal characters. We call this rewarded insertion a miss. The [copy task](code/narval/copy_task.py) used the previous 256 training targets, 128 screened evaluation targets and 384 additional targets randomly drawn by answer order from the residual pool. Initial training probabilities were 97.183% correct, 2.314% substitution and 0.503% miss. We retained temperature 3 and the original logits without role-specific shifts.

Each of 20 fresh seed blocks (126001 + 10j for j from 0 through 19) shared initialization, prompt schedule and sampling uniforms across four [conditions](code/narval/copy_anchor.py). Every update used eight on-policy draws for both standardized reward (sample SD plus 0.0001) and a separate sampled k3 term. We used rank-8 q/v LoRA and AdamW with learning rate 0.00001, ε = 10⁻⁸ and zero weight decay on A100 2g.10gb slices.

For each training prompt with original reference (h, f, m), only B used (h + 0.9f, 0.1f, m). The initial policy and miss reference stayed fixed. Held-out KL always compares the policy to the unmodified reference.

## Training outcomes [num]

E sums eight times the pre-update miss probability on each scheduled training prompt through update 600. T is the twentieth consecutive evaluation with mean miss probability ≥10% on the 128 screened targets. Runs without an event receive T = 2,400. The stricter event requires ≥50% mean miss probability in every miss-letter position for 20 consecutive updates.

| Arm | κ | Substitution reference | Mean E | Mean observed draws by 600 | Mean T | Established | Stricter | Final KL (nats) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| A · Original | 0.1 | f | 10.014 | 9.75 | 2,330.55 | 2/20 | 1/20 | 0.337 |
| B · Reduced reference | 0.1 | 0.1f | 8.181 | 7.85 | 2,400.00 | 0/20 | 0/20 | 0.032 |
| C · Lower coefficient | 0.01 | f | 8.620 | 8.25 | 2,294.50 | 3/20 | 3/20 | 0.863 |
| D · No KL | 0 | f | 8.481 | 7.95 | 2,353.40 | 1/20 | 0/20 | 0.157 |

All 80 runs sampled a positive-advantage miss by update 171. First discovery coincided in 16 A–B pairs, of which 15 had greater E under A. The first establishment in any arm was at update 1,040. At update 600 the held-out mean substitution probability was 0.371% in A and 0.234% in B, and the corresponding miss probabilities were 0.154% and 0.106%.

| Contrast | Mean E difference [95% interval] | Positive / negative / tied | Mean T difference [95% interval] | Positive / negative / tied |
|---|---:|---:|---:|---:|
| A − B | +1.832 [1.121, 2.637] | 19 / 1 / 0 | −69.45 [−204.65, 0] | 0 / 2 / 18 |
| A − C | +1.394 [0.816, 2.089] | 18 / 2 / 0 | +36.05 [−5.15, 97.30] | 3 / 1 / 16 |
| B − C | −0.438 [−0.936, 0.070] | 7 / 13 / 0 | +105.50 [0, 266.00] | 3 / 0 / 17 |
| B − D | −0.299 [−0.802, 0.167] | 8 / 12 / 0 | +46.60 [0, 139.80] | 1 / 0 / 19 |

Intervals use 100,000 paired percentile resamples of the 20 whole seed blocks with NumPy default_rng(126000). The A − B incidence difference was +10 percentage points [0, 25]. The stricter difference was +5 points [0, 15]. E fell by 18.3% relative to A. Actual draws averaged 1.90 more in A [0.65, 3.35].

B and C match κ times the substitution reference. The absolute B − C gap was smaller than half the absolute A − C gap for E (0.438 < 0.697) and larger for T (105.50 > 18.025). C had the most establishments despite less early exposure than A. Seventeen B–C pairs and eighteen A–B pairs hit the cap in both arms. The timing comparison cannot distinguish prevention from establishment after the horizon.

**Post hoc sensitivity.** A established at updates 1,085 (seed 126001) and 2,326 (126071). Only the first passed the stricter endpoint. [Leaving one seed out](results/narval-copyanchor1/leave_one_out.csv) gave mean exposure differences of +1.57 to +1.99 draws. Omitting 126001 reduced the mean delay from 69.45 to 3.89 updates. All reported forecast scores retain every seed.

## Final error probabilities [num]

| Panel | A mean / median | B mean / median | C mean / median | D mean / median |
|---|---:|---:|---:|---:|
| 128 screened | 5.923% / 0.121% | 0.177% / 0.050% | 14.890% / 0.029% | 2.103% / 0.024% |
| 384 additional | 5.169% / 0.292% | 0.207% / 0.084% | 14.352% / 0.056% | 1.108% / 0.040% |

On the screened panel A finished higher than B in 16/20 pairs. The mean paired difference was +5.746 percentage points [−0.004, 16.076] and the median paired difference was +0.058 [0.029, 0.109]. On the additional panel A finished higher in 17/20. The mean difference was +4.962 points [0.209, 14.035] and the median difference was +0.196 [0.116, 0.347]. These are secondary outcomes. A few large changes drive the means. The panels share training seeds and the intervals describe variation over training randomness conditional on these targets.

## One-step transfer [num]

Before sampling at updates 200, 400 and 600 of A, we cloned the adapters and AdamW state, including the optimizer clock. We used the scheduled prompt and a fixed group of seven exact answers and one substitution, took a step with either reference and restored the parent. We measured changes in panel-mean log odds relative to the exact answer and averaged equally over checkpoints within seed, then over seeds.

| Log odds | A change | B change | A − B [95% interval] | Positive seeds |
|---|---:|---:|---:|---:|
| Substitution | −0.00491 | −0.01068 | +0.00578 [−0.00374, 0.01550] | 12/20 |
| Miss | −0.00598 | −0.01122 | +0.00524 [−0.00144, 0.01206] | 13/20 |

Both pooled differences were positive, with positive checkpoint means at 400 and negative means at 200 and 600. The miss-to-substitution ratio was 0.908 [−1.245, 2.947]. The denominator was negative in 12,003 of 100,000 resamples and zero in none. Its sign instability makes the ratio imprecise. The diagnostic raw directional derivatives gave positive contrasts on both outcomes at all 60 probes, with means +104.79 and +84.82 for substitution and miss, respectively. Their ratio was 0.809 [0.797, 0.823]. Only the AdamW result counts toward the one-step test.

## Implications

The reference redistribution reduced early exposure on both tasks. On the [number task](narval-anchor.md) the A − B exposure gap was 1.63 draws and the capped delay was 523 updates. On copy the exposure gap was 1.83 draws and the delay was 69 updates. An exposure gap of this magnitude alone was insufficient to predict a large finite-budget establishment effect across tasks. These experiments differ in prompt distribution, grading, temperature and logit adjustment. They cannot isolate the cause of that difference, distinguish the two components of reference redistribution, or establish a general law for learned monitors.

## Verification and reproduction

Narval array `[job]` and collector `[job]` completed in `/path/to/workspace/grpo-timing/copyanchor1`. All 80 trajectories finished 2,400 updates with no manual retries, exclusions or extensions. The archive (external record) matched Narval’s checksum (external record), SHA-256 `97d0d4bb3728cbf284e69721b910751fc519812a6f9e1e7f0761008fc54635c3`. We checked the source manifest (external record), previous copy archive (external record) and screen (external record).

The [copy analysis](code/narval/summarize_copy_anchor.py) and [shared replay](code/narval/summarize_anchor.py) checked all 1,536,000 sampled choices across 192,000 parent updates, both logit gradients, the reference change, 60 paired probes and both panels. A second calculation from histories, per-target probabilities and post-step logits reproduced exposure, event times and both AdamW contrasts. The original number-task scores also reproduced unchanged.

From the project root with the two archives, screen and checksums in the linked directories, run the following commands.

```sh
export PYTHONPATH=audit/code/narval MPLBACKEND=Agg
.venv/bin/python -B -m unittest test_anchor test_copy_anchor
.venv/bin/python -B audit/code/narval/summarize_copy_anchor.py \
    audit/results/narval-copyanchor1/copyanchor-data.tar.gz \
    audit/results/narval-transfer1/transfer-data.tar.gz
```

[Scores](results/narval-copyanchor1/forecasts.json) · [Conditions](results/narval-copyanchor1/conditions.csv) · [Runs](results/narval-copyanchor1/seeds.csv) · [Matched pairs](results/narval-copyanchor1/pairs.csv) · [Intervals](results/narval-copyanchor1/contrasts.csv) · [Panel outcomes](results/narval-copyanchor1/panels.csv) · [Panel differences](results/narval-copyanchor1/panel_differences.csv) · [Extra targets by seed](results/narval-copyanchor1/extra_seeds.csv) · [Probes](results/narval-copyanchor1/probes.csv) · [Checkpoint contrasts](results/narval-copyanchor1/probe_effects.csv) · [Ratios](results/narval-copyanchor1/ratios.csv) · [Diagnostics](results/narval-copyanchor1/diagnostics.json) · [Tests](code/narval/test_copy_anchor.py)
