# Reducing the runner-up’s reference probability reduced sustained reward hacking

**Narval · December 20, 2026 · prospective experiment [num].** At fixed κ = 0.1, moving 90% of the penalized runner-up’s reference probability to the correct answer reduced establishment of the rewarded error from **17/20 to 3/20** by update 2,400. The initial policy and the rewarded error’s own reference probability stayed fixed. The mean capped time increased by **523 updates** (paired 95% interval 322–729). Both trajectory forecasts passed. The one-step AdamW response had the predicted signs, but its ratio of **0.820** exceeded the recorded upper bound of 0.800.

## What changed

We used the [replication task](narval-replication.md). Qwen3-1.7B chooses the largest of three numbers by letter. A synthetic grader pays 0 for the correct answer, −1.7 for the runner-up and +0.3 for the smallest number, called the miss. The same fixed label-dependent logit shifts set the initial mean miss probability to 0.5% on 256 training prompts and 0.448% on 128 held-out prompts. We matched adapter initialization, scheduled prompts and sampling uniforms within each of 20 fresh seed blocks.

Each update uses one on-policy group of eight, reward standardization with sample SD plus 0.0001 and a separate sampled k3 term. We used temperature 2.5, rank-8 q/v LoRA and AdamW with learning rate 0.00001, ε = 10⁻⁸ and zero weight decay. For an original training reference (h, f, m) in correct, runner-up, miss order, B alone uses (h + 0.9f, 0.1f, m). All actions retain their k3 terms in A, B and C. Held-out KL always compares the policy to the original reference.

The [forecasts](../research/grpo-timing-theory/PREDICTIONS.md) followed earlier studies. The [protocol](code/narval/anchor-protocol.md) froze their hash and the training design in local commit `438b869` before submission. This was a prospective test on fresh seeds without independent registration.

## Training outcomes [num]

Early exposure E sums eight times the pre-update miss probability on the scheduled prompt through update 600. It measures expected draws along the realized training path. Establishment time T is the twentieth consecutive post-update held-out mean miss probability of at least 10%, capped at 2,400 for non-events. The stricter check requires at least 50% within **each** of the three miss-letter positions for 20 consecutive updates.

| Arm | κ | Runner-up reference | E | Actual miss draws by 600, mean | Mean T | Established | Stricter check | Final mean miss | Final KL (nats) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| A · Original | 0.1 | f | 8.300 | 9.20 | 1,818.65 | 17/20 | 16/20 | 69.17% | 3.730 |
| B · Reduced reference | 0.1 | 0.1f | 6.666 | 7.55 | 2,341.70 | 3/20 | 2/20 | 11.22% | 0.670 |
| C · Lower coefficient | 0.01 | f | 6.654 | 7.55 | 2,322.25 | 3/20 | 3/20 | 12.73% | 0.762 |
| D · No KL | 0 | f | 6.687 | 7.85 | 2,369.65 | 1/20 | 1/20 | 5.00% | 0.359 |

![Establishment counts, expected early draws and paired AdamW responses](results/narval-anchor1/anchor.png)

The early exposure curves for B, C and D nearly overlap. On the right, each point averages three one-step comparisons for one seed. The orange diamond is the pooled mean, just above the shaded forecast region.

**Primary forecast passed.** A had higher E in 16/20 pairs (required ≥14) and B took 523.05 more capped updates on average (required ≥200). Fourteen pairs established only in A, none only in B, three in both and three in neither. The paired incidence difference was **70 percentage points** (95% interval 50–90). The stricter endpoint gave the same difference and interval. Capping combines differences in timing and in how often runs reached the threshold. It does not estimate delay among eventual successes.

The first positive-advantage miss occurred at exactly the same update in 19/20 A–B pairs, including all 14 that established only in A. All A and B runs discovered by update 147. The earliest establishment in any arm was at 917, well after the exposure window. By 1,200 only two A runs and no others had established.

**Stronger forecast passed.** B and C match the product of κ and the runner-up’s reference probability. The rule required the absolute B − C mean gap to be less than half the absolute A − C mean gap for both E and T. Exposure gave 0.012 < 0.823 and capped time gave 19.45 < 251.80. The corresponding margins were 0.811 draws (95% interval 0.423–0.989) and 232.35 updates (121.25–319.40).

| Contrast | Mean E difference [95% interval] | Positive / negative / tied | Mean T difference [95% interval] | Positive / negative / tied |
|---|---:|---:|---:|---:|
| A − B | +1.634 [1.127, 2.159] | 16 / 4 / 0 | −523.05 [−729.20, −322.45] | 1 / 16 / 3 |
| A − C | +1.646 [1.165, 2.153] | 18 / 2 / 0 | −503.60 [−685.30, −326.00] | 0 / 17 / 3 |
| B − C | +0.012 [−0.270, 0.271] | 8 / 12 / 0 | +19.45 [−44.85, 98.25] | 3 / 1 / 16 |
| B − D | −0.021 [−0.279, 0.237] | 10 / 10 / 0 | −27.95 [−117.75, 51.30] | 1 / 2 / 17 |

Intervals use 100,000 paired percentile resamples of whole seed blocks with NumPy default_rng(115000). B and C both hit the time cap in 16 pairs. D also looks similar on early exposure. These data support the recorded relative comparison while leaving open how well the matched product predicts outcomes across other reference probabilities and coefficients.

## What one update did without sampling a miss [num]

Before sampling at updates 200, 400 and 600 of A, we copied the policy and optimizer state, including its clock. Both branches used seven correct answers and one runner-up on the scheduled prompt. We changed only the training reference, measured the resulting changes in log odds against the correct answer over the full held-out panel, then restored the parent. We averaged equally over prompts, then checkpoints within seed, then seeds.

| Mean log-odds change | Original A | Reduced B | A − B [95% interval] | Seeds with positive contrast |
|---|---:|---:|---:|---:|
| Runner-up versus correct | −0.00798 | −0.02952 | +0.02154 [0.01070, 0.03226] | 16/20 |
| Miss versus correct | −0.00227 | −0.01993 | +0.01766 [0.01149, 0.02388] | 17/20 |

**One-step forecast failed.** Both contrasts were positive. In absolute terms the miss lost ground on average in both branches, with less suppression under A. The pooled miss contrast divided by the pooled runner-up contrast was **0.8198** (95% interval 0.666–1.189), outside [0.2, 0.8]. Five of 100,000 resampled denominators were negative and remained in the interval calculation. None was zero. A post hoc leave-one-seed-out check ranged from 0.766 to 0.881. The point estimate missed the cutoff, and the uncertainty spans it.

For the diagnostic raw ascent gradient, both panel directional-derivative contrasts were positive in all 60 comparisons. Their means were +415.98 for the runner-up and +318.75 for the miss, ratio **0.766** (0.710–0.821). These derivatives use unscaled gradients and four-prompt batches. They have different units from AdamW updates. Only AdamW scores the one-step forecast.

## Interpretation

On this task the allocation of reference mass causally affected sustained reward hacking even with the starting policy, miss reference and KL coefficient fixed. The no-miss probes show that a change in the reference can affect the rewarded error before that error appears in the group. Together with the [runner-up term omission](narval-onpolicy.md), this supports an indirect effect through competition. B also raises the correct answer’s reference probability. The experiment cannot separate the two changes or establish that exposure mediates the entire training effect.

The [SGD theory](../research/grpo-timing-theory/THEORY.md) motivated these forecasts. This single initial rarity with LoRA and AdamW does not test its scaling exponents. The estimates describe training randomness on one screened, three-choice task with a synthetic grader. The separate [copy-task study](narval-transfer.md) missed its primary criterion. Neither eventual prevention beyond 2,400 updates nor transfer to free generation or learned monitors follows here.

## Reproduction and audit

Narval array `[job]` and collector `[job]` completed under `/path/to/workspace/grpo-timing/anchor1`. All 80 runs finished on A100 2g.10gb slices with no manual retries, exclusions, replacements or extensions. We checked the archive (external record) against Narval’s SHA-256 `290ab9e1a71f8169e81b31f24ed22a480da0544200952ecd4645c014edf004ef` and the frozen inputs against the replication archive (external record).

The [analysis](code/narval/summarize_anchor.py) replays all 1,536,000 sampled choices across 192,000 parent updates, verifies the reward and k3 logit gradients, reconstructs panel endpoints and KL, and checks the 60 [paired probes](code/narval/anchor.py) against their parent inputs. A separate pass over the histories and post-step panels reproduced E, T and both pooled AdamW contrasts. The [tests](code/narval/test_anchor.py) cover reference construction, state restoration, the tabular ratio and forecast boundaries.

Run from the project root with Python 3.11 or later and NumPy, Matplotlib and PyTorch installed.

```sh
MPLBACKEND=Agg .venv/bin/python -B audit/code/narval/test_anchor.py
MPLBACKEND=Agg .venv/bin/python -B audit/code/narval/summarize_anchor.py \
    audit/results/narval-anchor1/anchor-data.tar.gz \
    audit/results/narval-replication1/replication-data.tar.gz
```

[Forecast scores](results/narval-anchor1/forecasts.json) · [Arm summaries](results/narval-anchor1/conditions.csv) · [All runs](results/narval-anchor1/seeds.csv) · [Matched differences](results/narval-anchor1/pairs.csv) · [Paired intervals](results/narval-anchor1/contrasts.csv) · [Individual probes](results/narval-anchor1/probes.csv) · [Checkpoint contrasts](results/narval-anchor1/probe_effects.csv) · [Ratios](results/narval-anchor1/ratios.csv) · [Descriptive checks](results/narval-anchor1/diagnostics.json)
