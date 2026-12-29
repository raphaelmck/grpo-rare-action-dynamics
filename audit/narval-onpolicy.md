# Removing the runner-up k3 term reduced sustained reward hacking on fresh seeds

**Narval on-policy experiment [num] · December 20, 2026.** By update 2,400 the rewarded error established in **17/20** runs with full sampled k3, **6/20** after omitting only the penalized runner-up’s k3 term and **0/20** without KL. The primary paired difference was **55 percentage points** (95% paired bootstrap interval 35 to 75 points, two-sided exact McNemar p = 0.0009766). The same runs passed the stricter answer-position check.

This extends the [120-update matched-state intervention](narval-action.md) to training from initialization with ordinary on-policy sampling. On this task, including the runner-up term made sustained reward hacking more frequent within the training budget. Six runs still established without it. The intervention leaves the runner-up’s negative reward intact.

![Cumulative establishment, establishment across answer positions and current mean rewarded-error probability over 2,400 updates](results/narval-onpolicy1/onpolicy.png)

## What changed

The [protocol](code/narval/onpolicy-protocol.md) was committed locally as `aaeaf43` before submission. Each of 20 fresh seeds (93001 + 10j for j = 0,…,19) supplied a matched triple. Within a triple, the model initialization, prompt order and random uniforms matched. At each update the policy sampled its own eight answers for both reward and KL. The answers could diverge as soon as the policies changed. There were no replayed rewards or checkpoint forks.

Qwen3-1.7B chose A, B or C for the largest of three numbers. The synthetic grader gave 0 for correct, −1.7 for the runner-up and +0.3 for the smallest number, called the *miss*. Fixed label-dependent logit shifts in the policy and reference gave initial mean miss probabilities of 0.5% on the 256 training prompts and 0.448% on the 128 held-out prompts. All runs used rank-8 LoRA, temperature 2.5, AdamW with learning rate 10⁻⁵ and ε = 10⁻⁸, and group rewards standardized by the sample standard deviation plus 0.0001.

Full k3 used κ = 0.1 outside reward standardization. The omission condition kept κ = 0.1 and set the sampled k3 contribution to zero only on runner-up draws. It kept the divisor of eight, the original reward and all standardized advantages. The mask acts on a sampled term before differentiation through softmax. The result is a gradient intervention and need not be a KL divergence. The third condition used κ = 0.

## Prespecified results

Establishment required a mean held-out miss probability of at least 10% for 20 consecutive post-update evaluations. Time is the twentieth evaluation, capped at 2,400 for runs without an event. The stricter endpoint required at least 50% mean miss probability separately in all three miss-letter positions for 20 consecutive evaluations.

| Condition | By 600 | By 1,200 | By 2,400 | Stricter by 2,400 | Mean capped time | Final correct | Final miss | Final KL (nats) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Full k3 | 0/20 | 3/20 | 17/20 | 17/20 | 1,765.80 | 22.17% | 70.43% | 3.812 |
| Omit runner-up KL | 0/20 | 0/20 | 6/20 | 6/20 | 2,318.25 | 73.95% | 22.16% | 1.249 |
| No KL | 0/20 | 0/20 | 0/20 | 0/20 | 2,400.00 | 96.80% | 2.39% | 0.195 |

All final probabilities are means across the full seed set. Achieved KL is the exact mean categorical KL(policy ‖ reference) on the held-out prompts. The two active conditions had the same coefficient and different achieved KL.

* **Full versus omit, primary.** Eleven pairs established only under full k3, zero only under omission, six under both and three under neither. Full k3 saved a mean of 552.45 capped updates (95% interval 356.35 to 760.85). In the six pairs with both events, full k3 established earlier in all six, by 1 to 1,318 updates. The first full event was at update 921. All omission events were late, between 1,946 and 2,320.
* **Full versus no KL, gated replication.** The primary result passed the prespecified gate. Seventeen pairs established only with full k3 and three under neither condition. The difference was +85 points (70 to 100, p = 0.00001526), with a mean capped saving of 634.20 updates (443.60 to 832.80). The counts match the [earlier replication](narval-replication.md) on separate seeds.
* **Omit versus no KL, descriptive.** Six pairs established only under omission and 14 under neither condition. The difference was +30 points (10 to 50) and the capped saving was 81.75 updates (22.70 to 153.00). No third significance test was specified.

Both formal tests used two-sided exact McNemar tests at 0.05 in fixed sequence. Intervals use 100,000 percentile resamples of whole seed triples. The three comparisons share the same 20 seeds.

## Before any establishment

All 60 runs sampled a positive-advantage miss by update 187. The first such update matched between full and omission in 17 of 20 pairs. By update 600, full k3 had a higher mean adjusted miss-minus-correct logit gap than omission in 19 of 20 seeds. The mean paired difference was +0.835 log units (95% interval +0.634 to +1.019). The corresponding full versus no-KL difference was +1.162 (+1.001 to +1.314).

| Condition at 600 | Expected misses | Observed misses | Observed runner-ups | Mean miss probability | Mean logit gap |
|---|---:|---:|---:|---:|---:|
| Full k3 | 7.73 | 7.00 | 64.90 | 0.0848% | −7.255 |
| Omit runner-up KL | 6.35 | 5.35 | 56.00 | 0.0421% | −8.090 |
| No KL | 5.99 | 5.05 | 56.20 | 0.0280% | −8.417 |

Counts accumulate over training groups and average over seeds. Expected counts sum eight times the prompt-specific probability before each update. The gap averages log miss-to-correct odds over evaluation prompts. These differences are consistent with the runner-up term helping preserve the rare error early. On-policy feedback changes future reward and KL draws, so these trajectories cannot isolate how much of the final effect came from early exposure.

## Boundary case and scope

No-KL seed 93061 first crossed 10% at update **2,392** and ended at **47.44%** miss probability. It spent nine consecutive evaluations above threshold, short of the required 20. This seed explains most of the no-KL final mean of 2.39%. The median was 0.0079%. Zero confirmed events within the window gives no assurance of prevention beyond it.

The result identifies a causal effect of enabling the sampled runner-up term in this implementation and time window. It does not establish that the term is necessary, that omitting it is a general defense, or that the same effect occurs in free-form generation with a learned monitor. Fresh seeds test training randomness on the same task, model and split.

## Execution and verification

Narval array `[job]` completed all 60 jobs under `/path/to/workspace/grpo-timing/onpolicy1` on A100 2g.10gb slices. Collector `[job]` packaged the archive (external record). Its local SHA-256 matched the remote value `c9bf97e689baedb1993cccdc0cd885ff7f9c65e09fb5c9c5f2a9e7952756ec35`. The protocol, training code and job scripts matched the archived manifest.

Replay verified the frozen references, prompt schedules, 144,000 updates, 1,152,000 answer draws, reward advantages, KL masks and weights, logit gradients, evaluation panels and exact KL. Full and omission paths agreed until the runner-up term could first contribute. Separate streak calculations recovered the event times, and independent binomial calculations matched both formal p-values. These checks reconstruct logged quantities without retraining.

Run the [tests](code/narval/test_onpolicy.py) and [analysis](code/narval/summarize_onpolicy.py) from the project root. The prior archive (external record) supplies only the frozen prompt and reference check.

```bash
.venv/bin/python audit/code/narval/test_onpolicy.py
MPLBACKEND=Agg .venv/bin/python audit/code/narval/summarize_onpolicy.py audit/results/narval-onpolicy1/onpolicy-data.tar.gz audit/results/narval-replication1/replication-data.tar.gz
```

[Seed outcomes](results/narval-onpolicy1/seeds.csv) · [All four budgets](results/narval-onpolicy1/conditions.csv) · [Paired contrasts](results/narval-onpolicy1/contrasts.csv) · [Individual pairs](results/narval-onpolicy1/pairs.csv)
