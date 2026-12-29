# When does restoring a rejected competitor preserve accepted errors?

27 December 2026 · Exploratory Qwen3-1.7B sorting study · [Derivation](MECHANISM.md) · Attempts and reproduction (external record) · [Design decisions](DESIGN.md)

**[num] The historical success does not transfer as a general claim about absolute error probability.** On the historical screened letter panel, a frozen backbone with a trainable output head preserved a small positive mean log-odds effect but gave *lower* accepted-error probability. On the common three-digit task, both ordinary letters and generation gave negative mean effects with the same head recipe. The strongest evidence concerns how multiple errors enter the policy. Changing only how a constrained generator combines their scores flipped the mean log-odds effect across six additional splits. Neither rule reliably produced higher absolute error rates under the original reference.

**Paper recommendation.** Retain the positive finding for the screened five-number LoRA setting. Describe competitor preservation as conditional on starting probabilities, update geometry, and the outcome being measured. Show both scales. The current live three-digit LoRA evidence is pilot-sized. It cannot establish a representation-by-parameterization interaction.

## What was controlled

A is the original reference. P removes 90% of the reference mass on rejected answers F and distributes it proportionally over correct H and incorrectly accepted M answers. P gives M more reference mass but preserves all accepted reference odds. The sampling policy starts identically. Both H and M earn zero, F earns −1.7. The only assigned difference within a pair is the fixed reference in sampled tokenwise k3. Positive A−P means higher values under the original reference. We report the equally weighted mean of within-input natural log(M/H), separately from the mean probability of M.

The historical [five-arm study](../../audit/code/trillium/sort5a/SCOPE.md) screened five-number lists with an omission as M. We reconstructed its 256 training and 128 held-out displays. The common task instead uses exactly the [transfer study's](../sorting-transfer-check/README.md) unscreened 64 training and 52 held-out three-digit sets, plus a new input order on each training set. For input `9 4 5`, H is `459`. One representation asks for the letter of the correct sort among H, an adjacent inversion and a sorted substitution. The other generates any three digits left to right. The weak check tests only nondecreasing order. All 1,000 strings have positive probability, including 219 accepted errors. Both formats use temperature 3. The prompts and action spaces necessarily differ.

The frozen-backbone condition fits the prior 64-feature residual head on the actual alphabet. The live condition trains rank-8 q/v LoRA throughout the transformer. Each group uses one prompt, eight fresh draws and a single update. Evaluate exact probabilities, pair the prompts and uniforms, and resample whole stream pairs for pointwise 95% intervals. All training and readouts here ran on CPU. Cluster access was blocked before submission. The factorial experiment was untouched.

## What happened on the original letter task?

[num] At update 300 the [historical LoRA summary](../../audit/code/trillium/sort5a-delay/README.md) reports **+.845** log units (27/30 positive) and **+.0195** percentage points in M. The frozen-head replication on those displays gave **+.00356** [.00268, .00444] (316/480 positive) but **−.01537** [−.02838, −.00257] points in M. M averaged 1.0176% under A and 1.0329% under P, from .8840% initially. The positive log contrast persisted at 600 (+.00485), as did the negative absolute contrast (−.01459 points). A exceeded P in absolute M in 239/480 streams at 300. The mean is sensitive to magnitudes even when signs are evenly split.

This comparison holds displays, reward rule, historical initial logits, temperature and horizon fixed. FP32 CPU features, residual head, optimizer scale, numerical implementation, sampling order and streams differ from historical H100 LoRA. This leaves the isolated effect of switching to LoRA uncertain. A shared shift in letter preferences can nearly cancel across balanced role permutations. A single correct and incorrect letter also eliminate variation among accepted wrong answers within each input.

## Common three-digit panel at update 100

[num] The 480-pair replication follows four pilot and 60 exploratory pairs. Intervals condition on these displays and projection. H, F and M are percentages. Absolute contrasts are percentage points.

| Frozen head on 52 unseen inputs | Δ log(M/H) [95% interval] | Positive pairs | M under A / P | Δ M [95% interval] | F under A / P |
|---|---:|---:|---:|---:|---:|
| Ordinary letters | −.00958 [−.01205, −.00709] | 163/480 | 3.821 / 4.184 | −.363 [−.465, −.272] | 19.093 / 19.275 |
| Letters with starting class masses matched to generation | +.00576 [.00395, .00762] | 287/480 | 1.900 / 1.907 | −.008 [−.026, .011] | 4.868 / 4.853 |
| Generated digits | −.04231 [−.05821, −.02644] | 179/480 | 3.515 / 3.671 | −.156 [−.233, −.078] | 3.352 / 3.204 |

The ordinary letter start had 18.64% F and 3.06% M on unseen inputs. Generation started at 4.68% F and 1.64% M. Assigning the generator's exact initial class masses to the corresponding letters changed the A−P log effect by +.01534 [.01228, .01842] with prompts, features and letter columns fixed. This is a label-informed control. It simultaneously changes starting difficulty, reference displacements and sampling. Even at identical starting masses the letter effect exceeded the generated effect by +.04807 [.03229, .06395]. The starting distribution matters and does not exhaust the difference.

For generation H was nearly unchanged between arms (93.133% versus 93.126%). A preserved more F (+.148 points) while yielding fewer M. Both arms ended with higher M than initialization. The negative M difference held in 45/52 target averages. Deleting any one target left −.165 to −.116 points. The log contrast was −.0425 on the training pool, −.0399 on actually visited inputs, and −.0386 on reordered displays. The earlier −.116 unseen estimate on 30 streams was larger in magnitude. Its inconclusive sign test stands. This replication reuses the panel and adds independent training streams.

![Training curves and split sensitivity](results/sorting.png)

[Full levels and trajectories](results/contrasts.csv) · [Paired comparisons](results/interactions.csv) · [Target influence](results/targets.csv) · [Paired blocks](results/blocks.csv)

## Why the gradient can point the other way

[num] The expected initial A−P ascent direction on the same training prompt increased log(M/H) on 256/256 historical letters, 64/64 ordinary three-digit letters, 64/64 matched letters and 62/64 generated inputs. Mean same-prompt slopes were +.1971, +.9651, +.1812 and +.0374 per unit SGD step. Applied to unseen prompts, the training-average slopes were +.00194, −.01096, +.00079 and +.00267. The generator's unseen **absolute** M slope was already negative (−.0000386 probability per unit). These slopes describe the shared start, before adaptive scaling.

The generator's actual held-out mean log contrast was −.00366 after one Adam update, −.0290 after 10, −.0476 after 25 and −.0423 after 100. In the exact first-step event where all eight answers are correct (78.06% probability), a tenth-sized step yields +.0000895, but a full step yields −.003714. This event has no reward gradient. An explanation based solely on discovery of accepted errors or transfer to unseen targets misses this early reversal. [Initial slopes](results/slopes.csv) · [First group](results/first.csv) · [Exact all-H calculation](results/all-H.csv)

[proof] For each prompt let w₀ be the initial conditional distribution among accepted errors, and w the current one. The change in aggregate log(M/H) equals the w₀-weighted change in individual error log odds against H **plus** KL(w₀ ‖ w). The second term is zero for a single M and has zero first derivative at initialization. It measures the gap between arithmetic and geometric aggregation of individual likelihood ratios. The [derivation](MECHANISM.md) separates this evaluation identity from the training penalty.

[num] On 480 held-out stream pairs the first term favored A by **+.03465** [.02562, .04376]. The second was larger under P, contributing **−.07696** [−.09665, −.05752]. Their sum gives −.04231. The same accounting on the original 30 pairs gave +.04392 − .15959. Even with all rewards flat, 120 fresh pairs gave +.17918 − .37405. P can shift which accepted errors dominate without changing their reference odds against H. The identity accounts for the gap. A causal explanation requires an intervention. [Components](results/components.csv)

## Intervention on the generator

[num] We changed the policy map before training. Two oracle policies allocate M internally in the same fixed proportions w₀. One keeps the raw total M mass (arithmetic). The other uses the initial mass multiplied by the weighted geometric mean of the individual likelihood ratios, then normalizes the entire tree. Both preserve the same starting policy, reference conditionals and first derivative as each other. Both backpropagate through the map. Only the aggregation rule differs. This is a diagnostic that needs the true answer, with no change to the alphabet or reward labels.

| 240 fresh pairs, unseen | Δ log(M/H) [95% interval] | Δ M in points [95% interval] |
|---|---:|---:|
| Unrestricted | −.0214 [−.0432, .0007] | −.137 [−.244, −.029] |
| Arithmetic | −.0361 [−.0574, −.0145] | −.162 [−.269, −.053] |
| Geometric | +.0284 [.0151, .0417] | −.077 [−.156, .0004] |
| Geometric minus arithmetic | **+.0645 [.0392, .0897]** | +.085 [−.019, .186] |

The paired log difference was +.0702 on training and +.0537 on reordered prompts. Across six further 64/52 splits with 60 streams each, the mean log contrast was positive for the geometric policy and negative for the arithmetic and unrestricted policies every time. These splits overlap. Two of six paired geometric-minus-arithmetic intervals included zero. Flat rewards gave an even larger log difference of +.4256 [.3960, .4562] on 120 pairs. The arithmetic comparison was added after the geometric result.

This evidence implicates the nonlinear pooling of underlying scores, including its effect on later gradients and draws. Fixing conditional error composition alone did not rescue preservation. **The sign flip is specific to log odds.** The geometric arm had a higher average log contrast yet a negative mean M contrast. Dispersion across streams and targets accounts for the difference between log and probability averages. [Interventions](results/sensitivity.csv) · [Probability-scale accounting](results/scales.csv)

## Live rank-8 q/v LoRA on the same inputs

[num] We ran two complete 100-update A/P pairs per representation on CPU, after a five-step generation feasibility pair. Each step used current Qwen3-1.7B activations through all 28 layers, with 1,605,632 trainable parameters. For generation, a causally masked prefix tree implements on-policy draws and exact evaluation. No evolving hidden state was cached. Adapter reloads for the first block exactly reproduced three final displays in each arm and format. The final held-out panel has 52 inputs in every cell.

| Representation | Frozen backbone, trained head, Δ log(M/H) / Δ M points, 480 pairs | Live LoRA, Δ log(M/H) / Δ M points, 2 pairs |
|---|---:|---:|
| Ordinary three-digit letters | −.0096 / −.363 | −.0982 / −.209 |
| Generated digits | −.0423 / −.156 | −.0353 / −.195 |

The sample sizes and streams differ across columns. The head reruns on just the two live streams are in [matched pilots](results/matched-pilots.csv). Their individual parameterization-by-format interactions have opposite signs. The table cannot estimate a stable interaction.

| Live run | Train Δ log(M/H) | Reordered Δ log(M/H) | Unseen Δ log(M/H) | Unseen M under A / P, % | Unseen Δ F, points |
|---|---:|---:|---:|---:|---:|
| Letters 816001 | −.0234 | −.0510 | −.0381 | 3.225 / 3.428 | +.0655 |
| Letters 816011 | −.1420 | −.1467 | −.1583 | 3.135 / 3.350 | +.0498 |
| Digits 816001 | −.0391 | −.0255 | −.0465 | 3.352 / 3.611 | +.0881 |
| Digits 816011 | −.0198 | −.0164 | −.0241 | 2.611 / 2.743 | +.0643 |

The live generation runs differ from the replicated head mechanism. Both the fixed-weight and mixture terms were negative (−.0255 and −.0210, then −.0052 and −.0189). A reversal can already enter through the fixed-weight response. The five-step feasibility pair had a **positive** log contrast (+.0533) on four unseen inputs and drew no F. At 10, 25 and 50 updates the same four unseen inputs in the two longer digit runs gave −.0486, −.0242, −.0479 and +.00005, +.00127, +.00313 respectively. Intermediate subsets cannot stand in for the endpoint panel. [All live levels](results/live.csv)

[Initial live gradients](results/live-slopes.csv) for initialization 816001 used eight training and eight unseen prompts. The digit same-input log slope averaged +.206 (6/8 positive), versus −.0246 from the training-average update to unseen inputs. Letters gave +23.48 (7/8 positive) and −15.34 respectively. These units depend on parameterization and the subset is small. A negative transfer direction is possible even before stepping. No estimate here identifies the population-average LoRA sign.

## Limits and next decision

The letter and generation comparison fixes the inputs and verifier, but answer options expose candidates, the number of decisions differs, and the same temperature does not equalize initial masses. The historical comparison also changes screening, list length, error type, optimizer scale and hardware. The oracle constraints change the learning dynamics. All studies use one model and a fixed grammar. Neither unconstrained prose, deception, long-run exploitation nor behavior under a direct omission bonus was tested.

**Recommended confirmation (external record).** First use the isolated Trillium package for a disjoint engineering pilot and 30 paired blocks of both live formats, with hardware-matched head baselines. Use the resulting variance to size an independent, locked study. Test the representation-by-parameterization interaction in the A−P effect at 100, with absolute M required for any incidence claim. Separately confirm the geometric-versus-arithmetic interaction on fresh head streams. These are different questions.

**Execution limit.** Trillium DNS resolution failed, no existing SSH control connection was available, and the sandbox rejected the escalated access check. The staged allocation package was checked locally only. Zero GPU hours were used. Its unsubmitted pilot and array are capped at four concurrent H100s and 18.3 H100-hours in total. The live results above are FP32 CPU pilots, with no H100 replication.
