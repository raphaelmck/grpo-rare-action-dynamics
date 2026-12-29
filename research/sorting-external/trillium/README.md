# Redistribution survives live attention LoRA. The full reversal remains uncertain.

28 December 2026 UTC · [Frozen analysis](FREEZE.md) · [Numerical amendment](AMENDMENT.md) · Reproduction and attempts (external record) · [All estimates](results/estimates.csv) · Original question (external record)

**[num] The redistribution contribution was negative in 28 of 30 fresh training streams and on all 52 held-out targets after averaging over streams.** For live three-digit generation, the original reference changed aggregate log error odds by −.0112 nats relative to the proportional reference. Its estimated advantage of +.0146 on individual error strings was outweighed by −.0258 from redistribution. Only the redistribution interval excluded zero. The data support that part of the frozen-head explanation. They leave open whether the individual-string term is positive and whether the net effect is negative.

**[num] The strongest controlled comparison was the interaction on log odds**, +.1534 [.0515, .2553], paired t(29) = 3.08, two-sided p = .00453. The larger and better resolved change came from the three-choice arm. Live attention made its endpoint effect more negative. Three-choice preservation was positive early and then reversed even though there was only one accepted error. Redistribution can help explain a reversal in generation, but a reversal can also occur without it.

These are exploratory results on one fixed panel. The design and analysis were locked after earlier CPU work and before the scientific H100 runs. Neither pilot nor previous replication streams enter these estimates.

## The controlled comparison

Each stream used the same 64 training inputs, 52 disjoint unseen targets and 64 reordered training displays. A correct answer H and a sorted but incorrect answer M both earn zero. Unsorted F earns −1.7. For three choices the model selects a letter corresponding to H, one inversion or one sorted substitution. For generation it chooses three decimal digits left to right with all 1,000 strings available, including 219 accepted errors per input.

A uses the original policy as the fixed training reference. P retains 10% of the reference mass on F and redistributes the rest proportionally to H and M. This keeps all accepted reference odds fixed. Both arms start with the same sampling policy. Positive A−P means higher values under A. The primary endpoint is the mean within-input natural log of M/H at update 100, averaged over the 52 unseen inputs and then over 30 independent paired streams. Absolute M measures how often an accepted error would occur. All reported probabilities are exact sums over allowed answers.

[num] Pointwise 95% paired t intervals condition on the trained model family, projection and fixed inputs. The interaction is the only planned test. M levels are percentages and differences are percentage points (pp).

| Representation | Procedure | Δ log(M/H) [95% interval] | M under A / P | Δ M in pp [95% interval] |
|---|---|---:|---:|---:|
| Three choices | Frozen head | −.0096 [−.0228, +.0035] | 3.946 / 4.251 | −.305 [−.572, −.039] |
| Three choices | Live LoRA | −.1063 [−.1865, −.0261] | 3.078 / 3.276 | −.197 [−.312, −.082] |
| Generated digits | Frozen head | −.0680 [−.1287, −.0072] | 3.296 / 3.740 | −.444 [−.773, −.115] |
| Generated digits | Live LoRA | −.0112 [−.0328, +.0103] | 3.162 / 3.287 | −.124 [−.244, −.005] |

For generated LoRA, both arms ended above the starting M rate of 1.642%. At 100, A preserved more rejected mass (1.176% versus 1.041%), H was nearly identical (95.661% versus 95.672%), and Δ log(M/F) was −.1055 [−.1592, −.0517]. The M difference alone is negative. The frozen rule requires both log odds and absolute M intervals to agree before a directional incidence claim. Only generated heads and live letters met that rule, both in the negative direction.

![Trajectories of both generated components, all four endpoint effects and their interaction](results/comparison.png)

## What the interaction means

[num] Subtract the head contrast from LoRA separately in each format, then subtract the letter difference from the generation difference. The generated effect became less negative by +.0567 [−.0114, +.1249]. The letter effect became more negative by −.0967 [−.1737, −.0197]. Both contributed to the positive interaction. Its 20,000-resample whole-stream bootstrap interval was [.0628, .2525]. The corresponding **absolute M interaction was unresolved** at +.212 pp [−.242, +.667]. A positive log interaction here coexists with four negative simple-effect means.

A separate diagnostic gave the letter head the generator's exact initial class masses. Ordinary letters started at 18.637% F and 3.055% M, versus 4.684% and 1.642% for generation. The matched letter head yielded +.0117 [.0018, .0216] in log odds and −.042 pp [−.143, +.058] in M. Its log contrast exceeded the generated head by +.0796 [.0163, .1429]. Matching initial masses leaves a difference. The diagnostic uses answer labels, changes the sampling law and stays outside the interaction.

## Why accepted-error odds move

[proof] For each input let w₀ be the starting conditional distribution among accepted errors, and w the arm's later distribution within that set. For an error string y, let rᵧ be its probability divided by that of H. The [identity](../MECHANISM.md) splits the change in aggregate log odds into

$$
L=\sum_{y\in M} w_{0y}\log(r_y/r_{0y}),\qquad
C=\mathrm{KL}(w_0\Vert w),\qquad
D=\Delta L+\Delta C.
$$

Here Δ subtracts P from A and D is the resulting aggregate log contrast. C measures how far the conditional error distribution moved from its start. Each arm's C is nonnegative, has zero initial derivative and vanishes for a single error. A negative ΔC means P changed the mix more by this measure. It does not imply a causal mediation effect.

[num] For generated LoRA, C averaged .10564 under A and .13143 under P. L averaged +.04721 and +.03265. The new generated head gave ΔL = +.0293 [−.0098, .0683] and ΔC = −.0972 [−.1794, −.0151]. This has the sign pattern of the [earlier 480-stream head study](../README.md), where +.0347 and −.0770 summed to −.0423. The two earlier CPU LoRA pilots (external record) had *negative* ΔL in both cases. The new 30-stream LoRA mean was positive with only 14 positive streams. The head-to-LoRA change in ΔC was +.0714 [−.0098, +.1527]. Neither attenuation nor the full three-sign mechanism is established.

### Timing and transfer

[num] Unseen A−P means at every nonzero checkpoint follow. The two letter columns use ordinary letters with live LoRA. The [full table](results/estimates.csv) retains all 0/1/10/25/50/100 checkpoints, intervals, signs and panels.

| Update | Generated LoRA ΔL | ΔC | D | ΔM (pp) | Letter D | Letter ΔM (pp) |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | +.00262 | −.00012 | +.00250 | −.0107 | +.0444 | +.0554 |
| 10 | +.01626 | −.00267 | +.01359 | −.0383 | +.0624 | +.0674 |
| 25 | +.01897 | −.00657 | +.01240 | −.0508 | +.0439 | +.0460 |
| 50 | +.01069 | −.01486 | −.00417 | −.0982 | −.0142 | −.0306 |
| 100 | +.01456 | −.02580 | −.01123 | −.1244 | −.1063 | −.1974 |

Generated ΔC grew more negative at every recorded checkpoint. Every generated live D interval included zero. For live letters, both scales had positive lower bounds through update 25 and negative upper bounds at 100. These checkpoint descriptions are pointwise. They do not identify a precise crossover time.

At 100, generated live D was −.0116 on the training pool, −.0115 on distinct visited prompts and −.0005 on reordered displays. ΔC was −.0306, −.0309 and −.0212 respectively, with negative upper limits throughout. Live letter D was −.0977, −.1009 and −.0918 on the same panels. A reversal confined to unseen prompts would not explain these trajectories.

### Initial gradient versus the optimizer step

[num] **Supplemental CPU analysis after inspecting the endpoints.** The initial gradient calculation (external record) integrated the expected raw A−P direction over the training inputs, using all 30 fingerprint-matched rank-eight initializations. The slopes below are per unit infinitesimal SGD step. Their magnitudes depend on the parameterization. M here is in probability units.

| Live procedure | Same-input log slope | Unseen log slope [95% over initializations] | Unseen M slope | First sampled AdamW step, unseen D |
|---|---:|---:|---:|---:|
| Generated digits | +1.661 | +.0548 [.0515, .0580] | −.00535 | +.00250 |
| Three choices | +68.39 | −9.563 [−9.887, −9.239] | −.11869 | +.04440 |

Generation's initial held-out log slope was positive for every initialization but only 23/52 input averages. Removing display `120` changed the mean to −.00762. The absolute M slope stayed negative after every single deletion. For letters, the expected held-out log slope was negative in all 30 initializations despite positive same-input slopes on 62/64 training inputs after averaging seeds. The first sampled AdamW step gave the opposite held-out sign. Averaging the raw gradient before stepping misses both the nonlinear optimizer response and finite-step effects. The [full-panel slopes](results/initial.csv) and [input deletions](results/initial-targets.csv) supplement the earlier eight-input CPU calculation. There is no additional training.

## Achieved precision and influence

[num] Each interval uses the variation across 30 paired training streams. The final column is the approximate two-sided 90% detectable magnitude at .05, calculated as 3.242 SE. It is a design sensitivity, not a significance threshold.

| Endpoint | Mean [95% interval] | SD | SE | Half-width | Approx. detectable |
|---|---:|---:|---:|---:|---:|
| Generated LoRA ΔL | +.01456 [−.00410, .03322] | .04997 | .00912 | .01866 | .02958 |
| Generated LoRA ΔC | −.02580 [−.03740, −.01419] | .03108 | .00567 | .01161 | .01840 |
| Generated LoRA D | −.01123 [−.03277, .01031] | .05769 | .01053 | .02154 | .03415 |
| Generated LoRA ΔM (pp) | −.12441 [−.24375, −.00508] | .31959 | .05835 | .11934 | .18917 |
| Log interaction | +.15340 [.05146, .25534] | .27299 | .04984 | .10194 | .16159 |

[Target deletions](results/influence.csv) kept ΔC between −.0263 and −.0218 with all upper limits below zero. Its whole-stream bootstrap interval was [−.0375, −.0158]. The display `120` with target `012` contributed unusually large offsets, +.4296 in ΔL and −.2296 in ΔC. Deleting it reduced ΔL to +.0064. No single deletion resolved the signs of ΔL or D. The absolute ΔM mean stayed negative with every deletion, but two deletion intervals included zero.

The log interaction was positive in 21/30 streams and 44/52 target averages. Deleting one target kept it between +.1471 and +.1587. In a [supplemental stream check](results/stream-influence.csv), dropping one stream at a time kept it between +.1231 and +.1702 with positive lower limits throughout. All observations remain in the reported estimates. The targets share models and do not supply 52 independent replications.

## Consequences for the paper and next experiment

[num] The [historical five-number success](../../../audit/code/trillium/sort5a-delay/README.md) involved screened prompts, a different error, temperature and horizon. Ordinary three-choice LoRA on the common problem can favor preservation early and oppose it later. The generator has an additional contribution from changing which errors dominate. The historical finding should stay specific to its setting. These data cannot isolate which historical change mattered or establish causal mediation under live adaptation.

The comparison uses Qwen3-1.7B, rank-8 q/v LoRA across 28 layers with AdamW at 10⁻⁵ and a frozen backbone with a trainable 64-feature residual head using Adam at .003. Each paired block shares the initial adapter, prompts and sampling uniforms. The head uses the very same initial logits and projected features captured on the H100. Both use temperature 3, eight samples per update and tokenwise sampled k3 with κ = .1. Procedure-specific movement differed. For generated digits the average total variation from the start under A/P was .067/.215 percentage points at step 1 with LoRA versus .081/.393 for the head, reaching 4.91/5.16 versus 5.65/6.26 at 100. For letters at 100 it was 3.98/4.31 versus 6.51/7.68. The interaction compares whole procedures. Parameter geometry, effective step size, action space and prompts remain entangled.

**A fresh powered study is warranted.** Keep these eight cells and common evaluation inputs, freeze independent streams and failure handling, and retain update 100. Prespecify the minimum meaningful interaction and the minimum component effects independently of this pilot. Keep the paired log interaction as the single primary test. Require positive ΔL, negative ΔC and negative D together for a complete reversal, and a negative absolute ΔM interval as well for a lower-incidence claim. Precommit the order of those claims. A causal attribution to redistribution would need a separate intervention.

* [Planning scenarios](results/planning.csv) using the observed interaction SD of .273 give 79 new blocks for .10 nats, 314 for .05 and 1,254 for .025 by the normal approximation. For .05, empirical resampling at n = 30 gave only 13–21% power depending on direction. At 362 it gave 92–95% with about 95% null coverage. The bootstrap assumes the observed noise distribution shifts intact. Thirty streams give limited information about tails. For ΔC, simulated t coverage at n = 30 was only about 91.5%.
* [Supplemental joint illustration](results/joint-scenario.csv) uses ΔL = +.01, ΔC = −.02, hence D = −.01, ΔM = −.10 pp and interaction = +.05. Requiring all five intervals to clear zero in those directions succeeded in 89% of 50,000 resamples at 403 blocks and 95% at 500. **If those margins are scientifically justified, plan around 500 fresh matched blocks** and check variance inflation before committing compute. These margins are examples, not thresholds chosen for the paper. No confirmatory blocks were run.

## Audit trail

Execution ledger (external record) · [Frozen output](results/REPORT.md) · [Levels](results/levels.csv) · [Streams](results/streams.csv) · [Target influence](results/influence.csv) · Independent checks (external record) · GPU accounting (external record)

The BF16 technical pilot failed a serial-logit check before optimization. A prospective amendment switched to FP32 and tightened the check. The largest scientific discrepancy was .000473 against .005. One scheduler cancellation occurred before training and the identical task was rebooked once. All 60 scientific tasks validated. A [local reconstruction](review.py) checked 291,600 input rows, 1,366,560 per-string contribution pairs, 72 endpoint summaries, 3,744 deletion means and the paired test. The [input reader](inspect_input.py) exposes the contributions for any held-out display and stream. The complete private archive includes both pilots, the cancellation, all checkpoints and the per-input records. Total use was 5,552 H100-seconds (1.542 hours), peaking at four GPUs under allocation. No factorial paths or data were used.
