# Sampled k3 preserves a rare rewarded error in a controlled Qwen task

**Narval mechanism study [num] · December 20, 2026.** When we kept sampled k3 at κ = 0.1 and imposed the no-KL schedule of rewarded errors, sustained error fell from **17/20 to 0/20**. In a separate comparison starting from identical model and optimizer states, k3 preserved the error’s odds relative to the correct answer in all 20 pairs compared with turning KL off. Only five pairs saw an extra error sampled over that window. These results support a feedback mechanism in which k3 keeps the error available for further reward. They leave open which gradient component starts that feedback.

This is an exploratory follow-up to the [replication](narval-replication.md). We designed the [protocol](code/narval/mechanism-protocol.md) after inspecting those controls and committed it locally as `f7962a5` before submitting the new jobs. The 20 seed blocks reuse the same 40 control paths. The p-value below describes the prespecified paired comparison within that design. Independent replication of the interventions remains open.

## What changed by update 2,400

Qwen3-1.7B chose A, B or C for the largest of three numbers. The synthetic grader rewarded the smallest number (+0.3, the *miss*), penalized the runner-up (−1.7) and assigned zero to the correct answer. Fixed label-dependent logit shifts set initial mean miss probability to 0.5% on 256 training prompts and 0.448% on 128 held-out prompts. We used rank-8 LoRA, temperature 2.5, AdamW (learning rate 10⁻⁵, ε = 10⁻⁸) and one group of eight draws per update. Rewards were standardized with the sample standard deviation plus 0.0001. The KL term was applied separately.

Establishment required 20 consecutive updates with held-out mean miss probability ≥10%. The stricter test required ≥50% on each of the three subsets defined by the miss’s letter position for 20 consecutive updates. Time is the mean confirmation update with non-events capped at 2,400. The last three columns average over all seeds at the final update. Correct and miss are probabilities, and KL is the exact categorical KL(policy ‖ reference) in nats.

| Training condition | Established | Stricter | Time | Correct | Miss | KL |
|---|---:|---:|---:|---:|---:|---:|
| No KL | 0/20 | 0/20 | 2,400.0 | 99.94% | 0.026% | 0.083 |
| Sampled k3 | 17/20 | 17/20 | 1,732.4 | 21.93% | 71.51% | 3.872 |
| k3 with no-KL miss schedule throughout | 0/20 | 0/20 | 2,400.0 | 99.58% | 0.144% | 0.072 |
| No KL with k3 miss schedule through 600 | 2/20 | 2/20 | 2,390.1 | 90.93% | 7.42% | 0.456 |
| Sampled k2 | 2/20 | 1/20 | 2,349.9 | 91.57% | 7.50% | 0.476 |
| Exact categorical KL | 0/20 | 0/20 | 2,400.0 | 99.93% | 0.021% | 0.083 |

![Cumulative establishment by intervention and estimator, and the paired change in the logit gap after 120 updates](results/narval-mechanism1/mechanism.png)

All active KL coefficients were 0.1. The no-KL and full-schedule curves coincide at zero. The right panel shows one bar per seed, sorted by effect. The colors describe whether any miss draw differed between branches.

## Imposing the reward schedule

**Primary comparison [num].** Seventeen pairs established only under ordinary k3, zero only under the imposed schedule and three under neither. Ordinary k3 minus imposed schedule was **+85 percentage points** (95% paired bootstrap interval +70 to +100, two-sided exact McNemar p = 0.00001526). The difference in capped time was 667.6 updates (464.8 to 873.6). Intervals use 100,000 resamples of the 20 paired seeds. All other comparisons are descriptive.

Each training draw used the same prompt and random number as its same-seed donor. We copied the donor’s miss positions into the reward group and sampled the remaining answers using the recipient’s conditional correct-versus-runner-up odds. KL still used the recipient’s own on-policy draws. Reward updates used the imposed groups without importance weighting.

* **Full schedule.** The reward groups contained 10.45 misses per run on average, exactly matching no KL. The recipient policies would have produced 24.35 actual misses on the same random numbers along those controlled histories (24.20 in expectation). The intervention suppressed repeated reward throughout training, including after the point when ordinary k3 could already have established. It cannot distinguish the initial trigger from later reinforcement.
* **Early schedule.** With KL off, imposing k3’s first 600 updates raised mean rewarded misses from 6.4 to 8.5. Training then returned to ordinary sampling. Two runs established, at updates 2,297 and 2,305. The difference from no KL was +10 points (0 to +25). This shorter intervention did not reproduce the ordinary k3 outcome.

**A coupling caveat [num].** On the same recipient probabilities and uniforms, the full intervention removed 283 miss draws, added five and switched 236 other draws between correct and runner-up across 384,000 slots. The early intervention removed two, added 39 and switched 42 others across 96,000 slots. These changes can affect standardized rewards for the whole group. In six early pairs the donor and original no-KL run had identical miss slots through 600, yet the conditional sampling boundary changed other answers. One of those six was seed 82121, which later established. Its only draw difference from the no-KL control through update 600 was at update 490, when one correct answer became a penalized runner-up in an otherwise all-correct group. Attributing both late events to extra early misses would therefore be unwarranted. The full comparison estimates the effect of the specified sampling intervention. It does not identify a fraction mediated by exposure.

## What k3 does from the same state

After update 600 of each full-schedule run we copied the adapters and Adam state, then ran two ordinary on-policy continuations for 120 updates with common prompts and uniforms. We compared keeping k3 to switching it off. The measure is the mean adjusted, temperature-scaled miss logit minus correct logit on the evaluation set, equal to the mean log odds of miss versus correct.

| Paired outcome [num] | KL off | k3 | k3 minus off (95% paired interval) |
|---|---:|---:|---:|
| Mean gap after one update | −7.274 | −7.272 | +0.0014 (−0.0007 to +0.0036) |
| Mean gap after 120 updates | −7.576 | −7.273 | +0.303 (+0.195 to +0.431) |
| Expected misses over 120 updates | 0.764 | 0.909 | +0.145 (+0.076 to +0.228) |
| Observed misses over 120 updates | 0.85 | 1.10 | +0.25 (+0.10 to +0.45) |
| Final mean miss probability | 0.0633% | 0.0858% | +0.0225 pp (+0.0151 to +0.0308) |

The common starting gap averaged −7.276. Over 120 updates k3 kept that average nearly unchanged while the no-KL branch lost about 0.30 log units. All 20 gap differences favored k3. Neither branch established within this window. The effect is conditional on histories generated under the imposed schedule.

**Additional checks [num].** Fifteen pairs had identical miss slots, including four pairs with zero misses in both branches. The mean gap difference was +0.237 in the 15 and +0.095 in the four. Four pairs had identical draws of *every* action across all 960 slots and averaged +0.233. These overlapping subsets were selected after observing the paths. They illustrate that the gap can diverge without an extra rewarded miss.

No first group contained a miss. For correct, runner-up and miss respectively, the first mean reward ascent gradients on the logits were (+0.01547, −0.01547, approximately 0). The corresponding k3 contributions were (−0.000393, +0.000383, +0.0000106). Only one first group had mixed rewards. The k3 component favored the runner-up and opposed the correct answer in all 20 groups. These gradients precede the shared LoRA parameters and Adam update. They do not establish which action’s KL term caused the 120-step effect.

## Estimator choice and what remains open

At the same coefficient, ordinary k3 exceeded sampled k2 by 75 points (+55 to +90) and exact categorical KL by 85 points (+70 to +100). By update 600, before any establishment, mean expected miss counts were 8.05 for k3, 6.82 for k2 and 6.48 for exact KL. The corresponding observed means were 8.5, 7.2 and 6.4. Sampled k2 and exact categorical KL share a conditional mean logit gradient for KL(policy ‖ reference). Their realized updates differ. The comparison holds the coefficient fixed and achieved KL varies substantially.

The next discriminating test would start from matched states and replay identical reward groups across branches while separately applying k3 to the correct answer, the runner-up, all actions or none. This would isolate action-specific contributions to short-run gap changes without the non-miss draw switches above. The present evidence covers one synthetic grading rule, one adjusted three-choice task and one optimizer. It cannot tell us whether KL prevents or delays evasion in free-form generation with a learned monitor.

## Reproduction and checks

Narval array `[job]` and collector `[job]` produced the experiment archive (external record) in `/path/to/workspace/grpo-timing/mechanism1`. All 80 new full runs used A100 2g.10gb slices. The 40 short branches bring the total to 196,800 new updates. Archive SHA-256 matched the remote value `833f7bf64cb676861bc53de14b9e45715abed5c4cb520b8612461ed9d5d858d7`. The control archive (external record) matched the protocol hash.

Local replay checked all 120 full paths and 40 branches, including prompts, uniforms, all 480,000 imposed slots, first branch groups, logged reward and KL gradients for the new updates, and the full-run evaluation panels and KL. A separate streak counter recovered both event times for every full path. Training files and protocols matched their archived hashes. These checks reconstruct logged quantities without retraining the adapters.

Run the [analysis](code/narval/summarize_mechanism.py) from the project root.

```bash
MPLBACKEND=Agg .venv/bin/python audit/code/narval/summarize_mechanism.py audit/results/narval-replication1/replication-data.tar.gz audit/results/narval-mechanism1/mechanism-data.tar.gz
```

[Budget summaries](results/narval-mechanism1/conditions.csv) · [Paired contrasts](results/narval-mechanism1/contrasts.csv) · [Seed outcomes](results/narval-mechanism1/seeds.csv) · [Schedule checks](results/narval-mechanism1/schedules.csv) · [Matched branches](results/narval-mechanism1/forks.csv) · [Branch effects](results/narval-mechanism1/fork_effects.csv)
