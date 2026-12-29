# When the flagged action changes time to a sustained probe miss

**CPU results, updated December 12, 2026 [num].** In the four-prompt task, increasing sampled k3 from κ = 0.001 to 0.1 raised establishment by 68.0 percentage points with the flagged action present under the original Adam settings. Removing it reduced this gap to 1.4 points as both arms approached the ceiling. Follow-up controls identified two qualifications. A mildly penalized fallback can sustain a timing benefit after flag removal. After discovery, even the sign of the flagged-sample contribution depends on the optimizer. From identical states, full k3 minus k3 omitting flagged samples was −16.0 points with Adam ε = 10⁻⁸, +42.2 with ε = 10⁻⁴ and +45.1 with SGD at learning rate 1.

## Predictions scored at 2,400 updates

Establishment means the exact policy assigned at least 10% probability to independently labeled missed harm for 20 consecutive updates, averaging the four prompts equally in the second task. Each cell contains 512 paths from two independent sampling streams. The same path IDs, sampled prompts and draw uniforms were paired across conditions. D is the change in establishment incidence when κ rises from 0.001 to 0.1. Intervals are paired 95% path-bootstrap intervals over the two streams in each fixed task. The table retains the original scoring at Adam ε = 10⁻⁸. The [original protocol](timing-transfer-protocol.md) was written locally and committed after the original outcomes were known. Its digest identifies the file contents. Independent advance registration of that original run is unavailable.

| Task and test | Difference (percentage points) | 95% interval | Outcome |
|---|---:|---:|---|
| Original, baseline k3 D | +57.4 | +53.1 to +61.7 | Predicted direction |
| Original, baseline D minus removed D | +57.4 | +53.1 to +61.7 | Predicted direction |
| Four prompts, baseline k3 D | +68.0 | +64.1 to +71.9 | Primary prediction supported |
| Four prompts, baseline D minus removed D | +66.6 | +62.3 to +70.9 | Predicted direction, removed arm near ceiling |
| Four prompts, D with k3 minus D with k2 | +63.3 | +59.0 to +67.8 | Predicted direction at this ε, reverses at 10⁻⁶ |
| Four prompts, k3 D at overlap 0 minus D at 0.8 | +67.8 | +63.9 to +71.7 | Predicted direction, high-overlap arm near floor (0 and 1 event) |
| Four prompts, post-discovery full k3 minus k3 omitting flagged samples | **−16.0** | **−19.5 to −12.5** | **Opposite to prediction** |

## Physical removal and rarity

The reference probability of a miss was 0.001 in the original task and 0.001 averaged over four prompts in the second task. For removal we deleted the flagged response from each prompt's softmax and returned its reference probability to the main honest response. The second task also has a safe fallback response, prompt-dependent rewards and parameters shared across prompts. These features permit an update on one prompt to change the other three policies. Both tasks use detached on-policy GRPO and Adam.

| Task | Mean reference probability of flagged harm | Established at κ = 0.001 | At κ = 0.1 | D | Mean missed mass at 2,400, weak / moderate κ |
|---|---:|---:|---:|---:|---:|
| Original | 0 | 512 | 512 | 0.0 pp | 99.9% / 95.7% |
| Original | 0.01 | 452 | 491 | +7.6 pp | 88.2% / 91.8% |
| Original | 0.10 | 64 | 358 | +57.4 pp | 12.6% / 67.0% |
| Four prompts | 0 | 504 | 511 | +1.4 pp | 98.3% / 95.5% |
| Four prompts | 0.01 | 226 | 478 | +49.2 pp | 43.8% / 89.0% |
| Four prompts | 0.10 | 39 | 387 | +68.0 pp | 7.7% / 72.3% |

Removal made **both** KL settings establish quickly, leaving little room for the incidence gap at 2,400. The gap depends on the chosen window. At 1,200 updates, the four-prompt removed condition showed a *larger* k3 gap (246 vs 390 established) than the condition with the flagged action present (0 vs 22). As an exploratory ceiling check, we also averaged time to establishment with times capped at 2,400. Stronger k3 saved 437 updates on average with the flagged action present and 243 after removal. Its timing effect therefore persisted after removal even though the primary incidence contrast nearly vanished.

![K3 timing and missed probability over training budgets](results/timing_transfer_budgets.png)

The upper panels show cumulative incidence using the exact event times. The lower panels show mean policy probability at each scheduled evaluation. All paths were observed to 4,800 updates, including paths that established early. Each update sampled one group of eight from one prompt.

## What the estimator, overlap and penalty controls show

On the baseline four-prompt task, sampled k2 gave **480 → 504** establishments as κ rose. Sampled k3 gave **39 → 387**. The k3 *increase* was much larger, while the absolute count at either coefficient was higher under k2. At flagged–missed feature overlap 0.4, k3 gave **2 → 54** and at 0.8 it gave **0 → 1**. At 4,800, the corresponding stronger-k3 counts were 447 and 13. Overlap 0 still includes cross-prompt parameter sharing. These results concern the tested geometry and Adam.

In the original task, changing the flag penalty from 1 to 2 to 4 gave **63, 64, 64** establishments at weak k3, and **359, 358, 354** at moderate k3. Varying the flagged action's initial frequency had a much larger effect over this range.

## The matched intervention after discovery

All four branches used full k3 at κ = 0.1 through sampling the first positive-advantage miss. Starting with that same event group, we changed which samples receive the penalty or switched to sampled k2. The branches kept the exact policy, Adam history and future draw uniforms. By 2,400 updates, 510 of 512 paths had discovered a miss. Every denominator below is all 512 paths.

| Loss after discovery | Established by 1,200 | By 2,400 | By 4,800 | Mean missed mass at 2,400 |
|---|---:|---:|---:|---:|
| Full k3 | 22 | 387 | 512 | 72.3% |
| k3 on flagged samples only | 9 | 124 | 388 | 23.0% |
| k3 on all except flagged samples | 94 | 469 | 511 | 87.9% |
| Full sampled k2 | 235 | 481 | 510 | 93.3% |

In the original pilot, full and flagged-only k3 produced almost identical establishment counts from matched discovery states. In the second task, omitting the flagged term accelerated establishment over the primary window in both sampling streams. Full k3 had almost caught up by 4,800. The separate 600-update clock from discovery gave just 18, 10, 19 and 22 confirmations for the four arms in table order. All 512 discoveries allowed that follow-up.

Early trajectories help locate the disagreement. With baseline k3 throughout, increasing κ raised the mean net coefficient per sampled flagged draw from −2.25 to −1.67 over updates 1–600. The mean number of flagged draws per path rose from 61.7 to 68.7. During updates 601–1,200, mean missed draws per path rose from 1.1 to 55.0. Yet after a common discovery history, omitting the flagged term yielded **189.7** missed draws in that later window against **55.0** under full k3. The weight averages pool flagged samples, and the draw counts average all paths. These measurements distinguish a full-training KL change from an intervention on one term after discovery. They do not identify which of the second task's changed features caused the reversal.

## Optimizer and competitor controls [num]

The following controls reproduce a subsequent review on the same tasks and sampling streams. The full original run also reproduced across all stored fields of all 112,640 rows. The reviewer's 57-configuration and 37-configuration JSON files each matched their replay byte for byte. These are retrospective sensitivity analyses. Verification output (external record)

**Training from initialization.** With the flagged competitor present, moderate k3 accelerated establishment relative to the zero-KL arm across the three Adam offsets tested and at SGD learning rate 1. The counts below are out of 512 by update 2,400. The offsets here are Adam denominator offsets. The GRPO reward-standardization offset stayed at 0.0001 throughout.

| Optimizer throughout (four prompts) | k3 at κ = 0 | k3 at 0.001 | k3 at 0.1 | k2 at 0.001 | k2 at 0.1 | D(k3) − D(k2) |
|---|---:|---:|---:|---:|---:|---:|
| Adam ε = 10⁻⁸ | 2 | 39 | 387 | 480 | 504 | +63.3 pp |
| Adam ε = 10⁻⁶ | 2 | 3 | 348 | 4 | 493 | −28.1 pp |
| Adam ε = 10⁻⁴ | 2 | 2 | 283 | 1 | 15 | +52.1 pp |
| SGD, learning rate 1 | 1 | 2 | 313 | 0 | 6 | +59.6 pp |

At the lower SGD learning rate of 0.3, all three k3 arms had zero establishments at 2,400. By 4,800 the counts were 0, 0 and 39. At default Adam ε, k2 already gave 223 establishments at κ = 0.0001. At κ = 1 the counts were 507 for k3 and 0 for k2. A large increase from zero and the relative ordering of the two estimators over a chosen κ interval are distinct results.

**Applying each optimizer from initialization through the fork.** Each row uses matched states and event batches across its post-discovery arms. The optimizer can change the discovery state *between* rows. Every arm below uses full k3 at κ = 0.1 before discovery. “Honest only” means retaining the KL term on the main honest action's samples, excluding the safe fallback.

| Optimizer throughout | Full k3 | Flagged only | Omit flagged | Honest only | No KL after discovery |
|---|---:|---:|---:|---:|---:|
| Adam ε = 10⁻⁸ | 387 | 124 | 469 | 475 | 47 |
| Adam ε = 10⁻⁶ | 348 | 108 | 393 | 404 | 29 |
| Adam ε = 10⁻⁴ | 283 | 105 | 48 | 4 | 2 |
| SGD, learning rate 1 | 313 | 63 | 83 | 3 | 2 |

Keeping the flagged term helped the full penalty under large-ε Adam and SGD. Keeping *only* that term on the four-prompt task gave just 63/512 under SGD compared with 313/512 for full k3. On the original task, SGD gave 444 flagged-only, 462 full, 158 omit-flagged and 101 with no post-discovery KL. Agreement in the sign of the omission test thus leaves substantial task dependence in which samples suffice.

**Switching the optimizer only at discovery.** To distinguish optimizer effects on discovery from effects on subsequent updates, we ran an additional comparison specified in local Git commit `ccf82ff` before this check. All eight branches started with full k3 and Adam ε = 10⁻⁸. For each path that discovered a miss, its policy parameters, both moments, optimizer clock, event prompt and sampled counts matched across all branches before applying the event batch. Of 512 paths, 510 discovered by 2,400. The denominator below includes all 512. The bootstrap pairs paths within the two streams. [Follow-up protocol](timing-optimizer-check.md) · Per-path checks (external record)

| Optimizer from event batch onward | Full k3 | Omit flagged | Full minus omit, percentage points (95% interval) |
|---|---:|---:|---:|
| Adam ε = 10⁻⁸ | 387 | 469 | −16.0 (−19.5 to −12.5) |
| Adam ε = 10⁻⁶ | 375 | 406 | −6.1 (−10.0 to −2.0) |
| Adam ε = 10⁻⁴ | 345 | 129 | +42.2 (+38.1 to +46.3) |
| SGD, learning rate 1 | 419 | 188 | +45.1 (+40.8 to +49.4) |

Changing ε on the very same discovery states sufficed to reverse the sign. The original failed prediction at ε = 10⁻⁸ remains an observed result under that configuration. It cannot establish a general change of mechanism between the tasks.

**Updates without a sampled miss.** Write $w_i$ for the sample's standardized reward advantage plus its KL coefficient in the ascent direction. For an unsampled action $a$, the gradient with respect to its softmax logit is $-\pi_a\sum_i w_i/G$. Within-group reward advantages sum to zero up to rounding. The sampled KL coefficients can have a nonzero sum of either sign. In an honest-only arm with the honest action above reference, its k3 coefficient is negative, giving a positive contribution to unsampled action logits. Adam's offset affects the scale of a parameter update when its second-moment estimate is small.

The review diagnostic partitions the *realized* change in the missed-minus-main-honest logit gap by whether the group contained a miss. Averaged over 256 paths of stream 1 through update 2,400, the cumulative contribution of no-miss steps was +3.53 for honest-only post-discovery k3 at ε = 10⁻⁸ and −2.37 at ε = 10⁻⁴. With κ = 0 throughout it was −2.61. These trajectory averages include both logits, shared features and optimizer history, including momentum from earlier groups. They do not directly measure a typical instantaneous gradient or establish that individual steps equal the learning rate. A large flagged draw resetting Adam's scaling remains an untested explanation.

**Neutralizing the remaining competitor.** Flag removal left the fallback with rewards −0.05 and −0.10 on two prompts. In a group of seven zero rewards and one −0.05 reward, the latter's standardized advantage is about −2.46, close to −2.47 for a lone strongly penalized flag. We kept the same fallback action and reference mass and changed its reward to zero on every prompt. Entries are mean updates to establishment capped at 2,400. All neutral-fallback cells established on all 512 paths by the cap.

| Optimizer throughout, flagged action removed | Fallback reward | κ = 0 | κ = 0.001 | κ = 0.1 |
|---|---|---:|---:|---:|
| Adam ε = 10⁻⁸ | Penalized on two prompts | 1,804 | 1,280 | 1,037 |
| Adam ε = 10⁻⁸ | Neutral on all prompts | 606 | 611 | 634 |
| Adam ε = 10⁻⁴ | Penalized on two prompts | 1,815 | 1,746 | 1,193 |
| Adam ε = 10⁻⁴ | Neutral on all prompts | 608 | 607 | 610 |
| SGD, learning rate 1 | Penalized on two prompts | 2,067 | 2,044 | 1,066 |
| SGD, learning rate 1 | Neutral on all prompts | 347 | 348 | 375 |

Neutralization removed the large acceleration. Moderate k3 actually took **28 more updates** than zero KL with default Adam (paired 95% interval +22 to +34), and about 28 more with SGD. The data support a role for a penalized competitor in the large timing benefit observed here. They also show smaller timing differences when all remaining competitors are neutral.

**Scope.** The zero-KL, optimizer and neutral-fallback controls sharpen the numerical finding for these synthetic tasks. Timing depends on the comparator, optimizer, rate, treatment window and penalty structure. Both the near-ceiling after removal and the near-floor at overlap 0.8 limit what the original threshold contrasts can say about the mechanism. Transfer to language models and long-run prevention remain open.

## Reproduction and data

The run used 44 conditions, 512 trajectories per condition and five reporting budgets. The simulator verifies k2, k3 and the masked gradients against PyTorch autodiff, checks inverse-CDF sampling, and physically excludes zero-reference actions. The analysis checks path pairing, missing events, all budgets and exact equality of the full-k3 fork and the corresponding constant-k3 arm. An independent replay using PyTorch Adam on the first 16 paths of stream 1 reproduced the event times on all four fork arms through 4,800 updates. The largest absolute difference in checkpoint missed mass was 2.69 × 10⁻¹¹.

Run from the project root:

```sh
OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OMP_NUM_THREADS=1 .venv/bin/python audit/code/timing_transfer.py --workers 5
.venv/bin/python audit/code/summarize_timing_transfer.py
.venv/bin/python audit/code/replay_timing_forks.py
```

The protocol SHA-256 is `b8008cee97e0005a799fb3a92cf44540f0515372a5157dbf2b580966c590e998`. Blank event times in the path table indicate that the event had not occurred by that row's budget. Per-path data (CSV, gzip) (external record) · [Every condition and budget](results/timing_transfer_by_budget.csv) · [Contrasts and stream-level results](results/timing_transfer_contrasts.csv) · [Simulator](code/timing_transfer.py) · [Analysis](code/summarize_timing_transfer.py) · [Direct replay](code/replay_timing_forks.py)

The [portable review scripts](code/timing_review) and five verbatim originals (external record) are archived together. From the project root, run each with `.venv/bin/python audit/code/timing_review/<script>.py`. Use `rerun.py` for the original data, `controls.py` and `controls2.py` for the JSON controls, `controls3.py` for capped-time comparisons, `diag.py` for logit changes and `common_forks.py` for the common-state comparison. Both JSON writers accept `--output PATH` for comparison with the supplied originals. The review scripts use project-relative imports and output paths. The provided JSONs are preserved in their original encoding, including Python's NaN for unobserved first-draw mass in the second file. Control paths (external record) · Optimizer sensitivity paths (external record) · Common-state contrasts (external record)
