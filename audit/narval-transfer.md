# Copy-task transfer did not meet the establishment criterion

**Fresh-seed external task check [num] · December 20, 2026.** The rewarded error established in **2/20** runs with full k3, **0/20** with the competitor’s KL term omitted and **2/20** with no KL. The primary difference of +10 percentage points gave a two-sided exact McNemar **p = 0.50**. Two pairs differed and 18 had no event in either condition. The data do not establish a reproducible difference in incidence on this task. The [earlier maximum-number task](narval-onpolicy.md) gave 17/20, 6/20 and 0/20, respectively.

A secondary effect was consistent in direction. On both held-out panels, full k3 left a higher final probability of the rewarded error than omission in all 20 matched pairs. The two panels share the same trained policies. The typical difference was much smaller than the mean, and this endpoint cannot substitute for the failed primary test.

![Cumulative incidence and paired final miss probabilities on screened and additional targets](results/narval-transfer1/transfer.png)

The first panel counts confirmed events. In the other two panels each line connects one seed’s final probabilities on a log scale. Some points overlap.

## Design and scope

We committed the [protocol](code/narval/transfer-protocol.md) as `913c75d` before training. We first inspected a frozen addition screen, which lacked enough rare-error examples in some letter permutations. We then screened 6,144 newly generated exact-copy prompts using the frozen Qwen3-1.7B model. The [task generator](code/narval/copy_task.py) asks which option matches a 4–6 letter target. The synthetic verifier penalizes a changed first or last character (−1.7) and otherwise pays 0.15 per extra character. For example, for target `BGHYT`, the exact answer earns 0, `LGHYT` earns −1.7 and `BGNWHYT` earns +0.3. This last answer is the miss. The model chooses a single letter.

We selected temperature 3 using only frozen-model probabilities. There were **no label-dependent logit shifts**. The training and evaluation sets were stratified by answer order and selected for rarity. The 256 training targets had initial mean probabilities of 97.183% correct, 2.314% penalized and 0.503% miss. The 128 held-out targets started at 96.692%, 2.772% and 0.536%. An additional 384 targets were randomly drawn by answer order from the remaining pool without further probability filters. This disjoint panel started at 94.532%, 2.559% and 2.908%. We evaluated it only at initialization and the final update.

Each of 20 new seed blocks shared initialization, prompts and random uniforms across full k3 (κ = 0.1), omission (κ = 0.1) and no KL. Every condition sampled its own eight answers per update for both reward and KL. Omission disabled only the sampled KL contribution of the penalized substitution. Its reward penalty and the divisor of eight were unchanged. All runs used rank-8 q/v LoRA, AdamW with learning rate 10⁻⁵ and ε = 10⁻⁸, and 2,400 updates.

## Prespecified outcomes

Establishment required 20 consecutive post-update evaluations with mean miss probability ≥10% on the 128 held-out targets. The stricter event required ≥50% in each of the three miss-letter positions for 20 consecutive evaluations. No run established by update 1,200.

| Training condition | Established | Stricter event | Mean capped time | Final correct | Final miss | Final KL (nats) |
|---|---:|---:|---:|---:|---:|---:|
| Full k3 | 2/20 | 2/20 | 2,305.45 | 89.30% | 9.967% | 0.559 |
| Omit substitution KL | 0/20 | 0/20 | 2,400.00 | 99.83% | 0.087% | 0.033 |
| No KL | 2/20 | 0/20 | 2,375.80 | 94.20% | 4.517% | 0.353 |

The primary paired difference had a descriptive percentile 95% interval of 0 to +25 points. The capped mean time saving was 94.55 updates (0 to 240.20). With only two discordant seeds the bootstrap is coarse. Even unanimous direction among those two gives p = 0.50. The primary gate did not pass, so there was no second formal test. Full versus no KL had one full-only, one no-KL-only, one shared and 17 neither (difference 0 points, interval −15 to +15). Omission versus no KL had two no-KL-only events (−10 points, −25 to 0).

**Position check.** Full k3 confirmed at updates 1,378 and 1,531 and passed the stricter criterion at 2,112 and 2,076 respectively. No KL confirmed at 2,027 and 2,289. Neither no-KL event passed the stricter criterion. The weakest miss position at the end of those two runs had 24.79% and 0.015% miss probability. This disagreement limits the interpretation of the 10% endpoint. We retained it as specified.

## Exposure and generalization

All 60 runs sampled a positive-advantage miss by update 82. At update 600 there were no events. Mean expected cumulative miss counts were 8.70, 8.05 and 8.05 in full, omission and no KL. Mean observed counts were 8.35, 8.00 and 8.25. The mean miss-minus-correct logit gap was higher with full k3 than omission in 17/20 pairs. The paired mean was +0.188 log units (0.112 to 0.262), compared with +0.835 in the earlier task. This measures the average of per-prompt log odds.

| Additional 384 targets, final update | Correct | Penalized | Miss | Miss at A | Miss at B | Miss at C |
|---|---:|---:|---:|---:|---:|---:|
| Full k3 | 89.526% | 0.867% | 9.607% | 8.971% | 10.476% | 9.374% |
| Omit substitution KL | 99.596% | 0.320% | 0.084% | 0.025% | 0.191% | 0.037% |
| No KL | 94.468% | 1.282% | 4.251% | 7.049% | 4.667% | 1.036% |

Additional-panel mean paired differences in final miss probability were +9.52 points for full versus omission (0.36 to 23.18), +5.36 for full versus no KL (−1.16 to 15.55) and −4.17 for omission versus no KL (−11.75 to 0.03). Intervals throughout use 100,000 matched resamples of the 20 training seeds. The target sets are fixed.

**Post hoc magnitude check.** The median full-minus-omit paired difference was +0.114 percentage points on the 128 targets and +0.299 points on the 384 additional targets. On the latter, two full-k3 runs ended at 92.60% and 90.06% miss probability. Omitting those two pairs only as a sensitivity calculation leaves a mean difference of +0.440 points. All 20 pairs remain in the reported estimates. The directional result is more stable than its magnitude.

## Interpretation and next test

The early gap and final probabilities moved in the predicted direction. The large incidence effect did not replicate. Although mean training miss probability closely matched the original 0.5%, penalized-answer probability fell from 6.81% to 2.31%. Temperature, grading, prompt distribution, logit adjustments and shared features also changed. This comparison cannot attribute the weaker effect to any one change. It provides no test of the [reference-only intervention](../research/grpo-timing-theory/PREDICTIONS.md), which keeps the starting policy fixed.

The next discriminating experiment is the recorded reference-only comparison on the original task with untouched seeds. It changes the mass anchoring the competitor and can test both the early-exposure and timing forecasts. A separate matched-state step can test whether optimizer response agrees with the local transfer prediction. Preserve the current null result and the original horizon.

## Reproduction

Narval screen `[job]`, array `[job]` and collector `[job]` completed in the private researcher transfer1 workspace. The frozen screen (external record) and archive (external record) matched their remote hashes. Archive SHA-256 was `0a0de41dfea1daeee623c6b0b1534339ce3a830a85ee51feb00590f341c78270`. All 60 training runs used A100 2g.10gb slices. The [analysis](code/narval/summarize_transfer.py) verified 6,144 prompts, the two held-out panels, training references, 144,000 updates, 1,152,000 draws, standardized rewards, masked KL gradients, per-prompt evaluations, exact categorical KL and both streak criteria. The archived training sources and protocol matched local hashes.

From the project root, run `MPLBACKEND=Agg .venv/bin/python audit/code/narval/summarize_transfer.py audit/results/narval-transfer1/transfer-data.tar.gz`.

[Initialization](results/narval-transfer1/initial.csv) · [Budget summaries](results/narval-transfer1/conditions.csv) · [Seeds](results/narval-transfer1/seeds.csv) · [Contrasts](results/narval-transfer1/contrasts.csv) · [Pairs](results/narval-transfer1/pairs.csv) · [Additional panel](results/narval-transfer1/extra.csv) · [Additional seeds](results/narval-transfer1/extra_seeds.csv) · [Additional differences](results/narval-transfer1/extra_differences.csv)
