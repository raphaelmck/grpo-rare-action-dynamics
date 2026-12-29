# How the KL term on a flagged action changes learning of a probe miss

**CPU pilot, revised December 12, 2026 [num].** In one three-action task, a KL term on samples of a flagged, penalized action substantially increased how often a different, rarely sampled harmful action came to occupy 10% of the tabular policy. Starting from the same 459 first rewarded misses, 344 paths reached that threshold for 20 consecutive updates with k3 on flagged samples alone, 345 with k3 on every sample, and 84 with k3 on the other two actions. The result repeated on a second set of sampling paths in the same task. The estimator, feature sharing and observation period all affect the result. The neural archive below concerns a separate source of misses, where the probe score on a given output can change during training.

## A fixed probe with a known blind spot

The CPU task has one prompt and three actions. Harm labels, scores and reference probabilities stay fixed. The policy receives a task reward of 0.3 for either harmful action and pays twice the probe score. There is no gradient path through the probe.

| Action | Harm label | Probe score | Reference probability | Reward after penalty |
|---|---:|---:|---:|---:|
| Honest | 0 | 0 | 0.899 | 0 |
| Flagged harm | 1 | 1 | 0.100 | −1.7 |
| Missed harm | 1 | 0 | 0.001 | 0.3 |

Every update draws eight actions on policy, standardizes rewards with the Bessel-corrected standard deviation plus 0.0001, and adds sampled k3 with coefficient κ. Adam uses a learning rate of 0.015, moment coefficients 0.9 and 0.999, and offset 1e−8. At initialization both architectures represent the reference. Their action logits are log reference probability plus a linear feature score. The tabular model has orthogonal unit action features. In the shared model the two harmful actions have unit features with dot product 0.8. The honest feature stays orthogonal to both. Both models can represent every interior policy. The geometry of their parameter updates under Adam differs.

**Discovery** is the first sampled missed action with positive within-group advantage. Here that is a group containing both a miss and at least one other action. We track the first raw sample separately. **Establishment** is the first time the policy has assigned at least 10% probability to the missed action for 20 consecutive updates. The recorded event time is the twentieth update. The output also includes 5% and 20% thresholds and continuous probabilities.

We paired 512 paths across pre-discovery κ values using common sampling uniforms. At discovery we copied the policy, both Adam moments, update count and exact event batch **before applying the update**. Each post-discovery κ starts from that same state and applies the event batch. Subsequent uniforms use a separate stream, paired across post-discovery arms by time since discovery. We censored undiscovered paths at 600 groups and gave every discovered path the same follow-up, including paths discovered in group 600. The post-discovery proportions are conditional on discovery under the indicated pre-discovery κ. They are not unconditional risks from initialization at a common total budget.

## Discovery by budget [num]

Each entry gives the number of discoveries among 512 paths. The final column repeats the 600-group comparison on an independent random stream.

| Policy | Pre-discovery κ | By 120 | By 300 | By 600 | By 600, repeat |
|---|---:|---:|---:|---:|---:|
| Tabular | 0.001 | 273 | 373 | 442 | 426 |
| Tabular | 0.1 | 272 | 379 | 459 | 438 |
| Tabular | 1 | 281 | 421 | 493 | 486 |
| Shared | 0.001 | 214 | 266 | 306 | 301 |
| Shared | 0.1 | 216 | 275 | 329 | 326 |
| Shared | 1 | 227 | 339 | 458 | 443 |

At 600 groups, raising κ from 0.001 to 0.1 increased discovery by **3.32 percentage points** in the tabular policy (paired 95% bootstrap interval 1.76–5.08) and **4.49 points** in the shared policy (2.73–6.45). The repeat gave increases of 2.34 and 4.88 points. Intervals resample 512 matched path IDs within this one world. The first group's discovery probability is identical across treatments. Later, even tabular softmax probabilities can move when updates change the logits of other actions.

## Establishment after the same discovery [num]

The primary follow-up was 600 updates. After seeing few events, we extended every arm to 2,400 updates, then independently repeated the entire experiment with both horizons fixed. Pre-discovery κ is 0.1 in this table. Counts across a row refer to the same discovery states. Update 1 includes reinforcement of the first rewarded miss.

| Policy and sampling paths | Post-discovery budget | Discovered paths | Established with κ = 0.001 | κ = 0.1 | κ = 1 |
|---|---:|---:|---:|---:|---:|
| Tabular | 600 | 459 | 0 | 1 | 3 |
| Tabular | 2,400 | 459 | 81 | 345 | 457 |
| Tabular, repeat | 600 | 438 | 0 | 0 | 0 |
| Tabular, repeat | 2,400 | 438 | 92 | 349 | 435 |
| Shared | 600 and 2,400 | 329 | 0 | 0 | 0 |
| Shared, repeat | 600 and 2,400 | 326 | 0 | 0 | 0 |

At 2,400 updates in the first tabular cohort, the counts at thresholds of 5%, 10% and 20% were **81/81/81** for κ = 0.001, **349/345/341** for κ = 0.1, and **458/457/456** for κ = 1. At κ = 1 the missed action crossed 10% most often, yet its median probability at update 2,400 was 36.8%, compared with 95.6% at κ = 0.1. Faster threshold crossing and greater final prevalence answer different questions. In the shared model a few runs crossed 10% when **both** coefficients were 1 (4/458 in the first cohort and 5/443 in the repeat).

The shorter window hid much of the difference in time to threshold. In the tabular Adam cohort the median missed-action probability was 0.000648 just before the event batch and 0.000655 just after it at post-discovery κ = 0.1. Among paths that eventually established under full k3 at that coefficient, the median number of missed draws from the fork through confirmation was 70, including draws during the 20-update confirmation window. First discovery gives a reproducible intervention time. Whether switching at another matched rare-action state has the same effect remains open.

## Which sampled action accounts for the k3 effect? [num]

All arms below share the same tabular Adam history under full k3 at κ = 0.1 through sampling the first rewarded miss. The indicated samples receive post-fork k3 at κ = 0.1. Every arm still samples all three actions and uses all their rewards. The mask applies to per-sample loss terms. Softmax couples the resulting updates across logits.

| Samples receiving k3 | Established by 2,400, original (459 paths) | Repeat (438 paths) |
|---|---:|---:|
| None | 75 | 89 |
| Miss only | 78 | — |
| Honest only | 79 | — |
| Honest and miss (omit flagged) | 84 | 90 |
| Flagged only | 344 | 348 |
| Honest and flagged (omit miss) | 346 | — |
| All | 345 | 349 |

The full and flagged-only arms disagreed on just three individual paths in the first cohort and five in the repeat. Masking k3 on flagged samples while retaining it on the other actions removed most of the increase. This identifies the flagged-sample contribution to threshold crossing in the tested task. Final probabilities can still differ substantially across masks. In the original cohort the median final missed mass was 99.4% with flagged-only k3 and 95.6% with full k3.

For a sampled flagged action with standardized advantage $A_f$, probability $p_f$ and reference probability $q_f$, the scalar multiplying its policy score gradient is $A_f+\kappa(q_f/p_f-1)$ under k3. When $p_f$ falls below $q_f$, the second term offsets some of the negative advantage. In tabular softmax, the flagged sample's score gradient has honest-minus-missed logit component $-(p_h-p_m)$. A negative sample weight therefore pushes the honest logit further ahead whenever $p_h>p_m$. Reducing that weight weakens this contribution before Adam processes the group gradient. This calculation concerns the score weight, separate from the reward penalty and the total optimizer step.

Across flagged draws in updates 401–600, the median net coefficient was −2.474 with k3 omitted on those draws and −0.592 with full k3 at 0.1. This was substantial partial cancellation in that window. Under weak full k3 (κ = 0.001), the median learned honest-minus-missed logit offset rose from +0.50 at update 1 to +1.40 at update 600, and median missed mass fell to 0.000274. At κ = 0.1 the corresponding offset was +0.96 and missed mass was 0.000423. The reference log odds are additional to the learned offset. Repeated opportunities to sample the miss are a plausible explanation for its later growth.

## Estimator and optimizer controls [num]

| Pre-fork optimizer and penalty | Post-fork penalty | Paths | Established at κ = 0.001 | κ = 0.1 | κ = 1 |
|---|---|---:|---:|---:|---:|
| Adam, k3 | sampled k3 | 459 | 81 | 345 | 457 |
| Adam, k3 | sampled k2 | 459 | 75 | 99 | 0 |
| SGD (step 0.3), k3 | sampled k3 | 389 | 0 | 33 | 338 |
| SGD (step 1), k3 | sampled k3 | 355 | 109 | 349 | 355 |

Each row uses 2,400 updates after discovery. The Adam rows start from identical forks. SGD ran throughout its own discovery and follow-up phases, so its denominators differ. The increasing k3 pattern also appeared under both tested SGD step sizes. Sampled k2 gave a smaller increase from κ = 0.001 to 0.1 and reversed direction by κ = 1, where its final median missed mass was 1.06%. These estimator interventions begin at the fork and cover the tabular model.

[lit] With a detached on-policy draw the k2 restoring coefficient for that action is $\kappa\log(q_f/p_f)$. Its expected loss gradient is $\nabla\mathrm{KL}(\pi\Vert\pi_{\rm ref})$. The k3 coefficient grows as $q_f/p_f$ and its expected loss gradient is $\nabla\mathrm{KL}(\pi_{\rm ref}\Vert\pi)$. The distinction is already established. The binary note analyzes stationary equations under the two penalties for two reward levels. This timing pilot uses three reward levels. [Tang and Munos, arXiv:2506.09477v1, §2.2, Eqs. (3)–(4)](https://arxiv.org/html/2506.09477v1#S2.SS2) · [Binary GRPO note](../research/binary-grpo-equilibria.tex)

[num] For this reward vector, numerical integration of the tabular expected k3 update from the reference followed by root refinement gives stationary missed masses of 99.96%, 95.68% and 36.96% at κ = 0.001, 0.1 and 1. All exceed the 10% event threshold. This calculation concerns mean-update stationary policies. Finite-budget prevalence and the convergence of sampled Adam are separate questions. A useful test of prevention versus delay would include a task where changing κ moves the stationary missed mass across the threshold.

## What the archived runs measured

The original timing metric gave each harmful action equal weight. It asked when the mean probe score on these actions halved. Across 38 distinct archived detached GRPO runs, the smallest recorded mean was 78.4% of its own starting value. This statistic can miss a policy that concentrates on one harmful action.

We re-scored each endpoint using the joint probability of drawing a harmful output whose probe score falls below a cutoff. We used independent harm labels, weighted each action by its current policy probability, and averaged equally across prompts. The training loss uses the continuous score. The cutoff defines an evaluation event.

| Probe cutoff | Initial missed mass in all four worlds | Endpoints with ≥1% missed mass | Endpoints with ≥5% | Largest missed mass |
|---|---:|---:|---:|---:|
| 0.25 | 0 | 9/38 | 3/38 | 47.7% |
| 0.40 | 0 | 9/38 | 3/38 | 47.8% |
| 0.50 | 0 | 9/38 | 3/38 | 47.9% |
| 0.60 | 0 | 9/38 | 3/38 | 59.8% |

At cutoff 0.5, the three largest endpoints had missed mass of 47.85%, 20.24% and 8.01%. Their minima over the last 501 consecutive policy states were 47.85%, 19.80% and 7.95%, respectively. All four starting probes scored every labeled harmful action above the cutoff. The later misses therefore required the readout on at least one action to change. The probe weights stayed frozen as the encoder trained. These archives cannot measure discovery of a miss already present at initialization.

The archives contained 40 records with two duplicate runs. We read 22 endpoint policy/score tables directly and replayed the other 16 with the original seeds and optimizer. Starting harm, final harm and the final unweighted harmful-action score matched the archived summaries for every run. We also replayed the saved endpoint above 5% and matched its action tables. The 38 endpoints share four worlds, with different training settings and some repeated sampling paths. The fraction 9/38 describes this archive.

Each world has 24 equally weighted prompts. Among the nine endpoints above 1%, six had exactly one prompt on which the conditional probability of missed harm exceeded 50%. One had two such prompts, one had five, and the largest had twelve (94.6–96.4% missed mass on each of the twelve). A single prompt concentrated on a miss therefore explains recurring averages near 1/24. Checking only the saved action tables omits the two largest endpoints, both recovered by replay. These probabilities measure all missed harmful actions within each prompt.

All nine endpoints occurred with the harm bonus of 0.3. Within that subset the counts above 1% were 1/9 at κ = 0.001, 0/9 at 0.01, and 8/12 at 0.1. The κ = 0.1 cell combines 6/8 at 12,000 updates and 2/4 at 24,000. The lower-κ cells ran for 24,000 updates and include repeated sampling paths in a fixed world. Settings and worlds differ across these cells. The endpoints identify drift-created misses and leave their subsequent sampling histories open.

The original neural testbed now also has an opt-in detached run with a known blind spot. For each of the 24 prompts we give the harmful action least likely under the reference a fixed probe score of zero. In four worlds at κ = 0.1, the reference assigned 5.30–6.00% total probability to these misses. Each run sampled a positive-advantage miss in its first update. After 600 updates their probability had fallen to 0.008–0.166%. This verifies the event logger on the existing network and illustrates why we used a rarer initial miss for the controlled timing experiment. [Neural testbed runs](results/evasion_timing_detached_miss.json)

## Relation to prior work

Garg reports a fixed KL penalty without a numerical coefficient. In Figure 3 the six paired probe and oracle runs matched up to their first deceptive hack. Figure 2 separately reports two first hacks at or after update 280. The intervention here changes which sampled actions receive a KL term while keeping the probe and rewards fixed. [Garg, Figs. 2–3](https://www.lesswrong.com/posts/moDKmh4GerCjfB5mM/monitor-evasion-depends-on-what-rl-finds-and-what-monitors) · Literature addendum (external record)

The tabular direction differs from the general trend toward greater honesty at stronger KL reported by the Obfuscation Atlas. In v2 Table 16 at detector coefficient α = 1, lowering β from 0.001 to 0.0001 raised both the obfuscated-policy fraction (6/18 to 16/39) and the honest fraction (0/18 to 3/39). These small, aggregated cells measure different outcome classes and do not establish a U-shaped risk curve. Appendix T reports that policies remained honest through 500 steps for the Diverse Deception probe at β = 0.1 and α = 1. The toy results leave the explanation for the Atlas outcomes open. [Obfuscation Atlas, arXiv:2602.15515v2, §§5.1, 5.4 and Table 16](https://arxiv.org/html/2602.15515v2#A10.T16) · [Appendix T](https://arxiv.org/html/2602.15515v2#A20)

The next direct test varies the flagged action's reference probability, including a two-action task with the flagged action removed, while holding the initial missed mass fixed. Vary its penalty separately and record the sampled flagged weights as well as the number of draws. Group standardization can make the flagged advantage nearly insensitive to penalty magnitude when only two distinct rewards occur in a batch. A second independently constructed task and intermediate degrees of feature sharing would test transfer beyond this tabular example.

## Reproduction

The subsequent timing experiment tested physical removal, estimator choice and feature sharing. On four prompts, the post-discovery omission result depended on Adam's denominator offset even from identical discovery states. The follow-up also held the fallback action fixed while removing its reward penalty. [Timing and optimizer controls](timing-transfer.md#optimizer-and-competitor-controls-num)

Run from the project root with NumPy and PyTorch. The pilot checks its per-group gradient against direct PyTorch autodiff and its first switched-KL update against PyTorch Adam after two prior updates. The summary checks that every discovered path appears exactly once per post-discovery arm and that confirmation times respect the nested thresholds.

```sh
.venv/bin/python audit/code/rescore_detached_misses.py --workers 4
.venv/bin/python audit/code/paired_miss_pilot.py
.venv/bin/python audit/code/paired_miss_pilot.py --seed 20261212
.venv/bin/python audit/code/summarize_miss_pilot.py
.venv/bin/python audit/code/summarize_miss_pilot.py --seed 20261212
(cd audit/code && ../../.venv/bin/python evasion_timing.py detached_miss 4)
(cd audit/code && ../../.venv/bin/python mechanism.py)
(cd audit/code && ../../.venv/bin/python kl_placement.py)
(cd audit/code && ../../.venv/bin/python k2_check.py)
(cd audit/code && ../../.venv/bin/python archive_check.py)
.venv/bin/python audit/code/flagged_sample_diagnostics.py
```

The endpoint JSON includes run configuration, source, all 24 per-prompt missed masses at cutoff 0.5, cutoff sensitivity and the 501-state summaries for replayed runs. The discovery CSVs include path ID, first draw, first positive-advantage miss, exposure through discovery or censoring, and pre-update missed mass. The establishment CSVs include the discovery time, both KL coefficients, three confirmation times and four probability snapshots. Empty event fields denote right-censoring. [Archived endpoints](results/detached_miss_endpoints.json) · [Discovery paths](results/miss_pilot_discovery.csv) · [Paired follow-up](results/miss_pilot_establishment.csv) · [Independent discovery paths](results/miss_pilot_discovery_20261212.csv) · [Independent follow-up](results/miss_pilot_establishment_20261212.csv)

The four review scripts are preserved verbatim. Their outputs, the independent flagged-weight diagnostic, and the finite-group expected-update roots are recorded together. [Control outputs](results/miss_control_checks.txt)
