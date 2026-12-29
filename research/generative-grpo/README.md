# Does competitor allocation preserve errors in generated answers?

27 December 2026 · Exploratory local CPU evidence · [Design](design.md) · Run record (external record) · Code and reproduction (external record)

**[num] There is a same-input mechanism in short autoregressive sorting. The held-out pilot went in the opposite direction.** I would pursue the transfer question before claiming that the existing result generalizes. The diagnostic is conditional on four inputs and the geometry of a trainable output layer. None of these estimates is confirmatory.

![Sorting response by input and seed](results/sorting.png)

## What happened

Qwen3-1.7B generates three digits from left to right. At each position it can emit any digit, including digits absent from the input. All 1,000 strings have positive probability. The grader accepts nondecreasing output but forgets to check the multiset. For input `6 9 8`, the correct answer H is `689`, an example rejected competitor F is `698`, and both `678` and `688` are accepted errors M. These classes are computed *after* generation. Output width, token count and termination are identical across outcomes.

A is the original reference. P removes 90% of the probability of every F string and redistributes it proportionally over all accepted strings. Thus P has **more** reference mass on M while preserving every accepted string's reference odds against H. Only the KL term sees this change. A0 and P0 assign identical reward to H and M, and penalize F. All contrasts below subtract P from A unless otherwise stated.

[Num] Exact held-out probabilities at update 100, averaged across four leave-one-out folds and four paired streams, follow. Each number is obtained by summing model probabilities, with no Monte Carlo evaluation error. Training remains stochastic.

| Sorting condition | H | F | M | Mean log(M/H) |
|---|---:|---:|---:|---:|
| Initial | 95.422% | 3.759% | 0.820% | −5.107 |
| A0 original | 96.986% | 2.163% | 0.850% | −4.844 |
| P0 proportional | 94.111% | 4.428% | 1.461% | −4.446 |
| B0 mass moved only to H | 94.133% | 4.428% | 1.439% | −4.480 |
| A with M bonus | 83.648% | 2.868% | 13.484% | −3.197 |
| P with M bonus | 76.023% | 2.681% | 21.296% | −2.489 |

* **Neutral transfer failed.** A0−P0 in mean log(M/H) was −0.398. The four fold-averaged seed differences were −0.163, −0.199, −0.476 and −0.754. M differed by −0.611 percentage points and F by −2.265 points. Both were lower under A in all four seed averages. The paired log(M/F) difference was only −0.030. The two errors mostly moved together relative to H. On training inputs, log(M/H) was +0.051 with two of four positive, and M was −0.017 points. These are weak, scale-dependent training results.
* **One input matters disproportionately.** All four held-out input means for M were negative. Input `698` contributes 81% of the signed sum, and excluding it leaves −0.153 points. On this input, `678` alone fell from 1.850% under P0 to 0.193% under A0 and contributes 68% of the overall signed gap. By contrast, `688` rose from 0.279% to 0.523%. This post hoc example illustrates why an individual output can mislead. The subclass of sorted wrong strings made only from input digits contributed −0.086 points in aggregate.
* **Verifier incentives matter.** Adding +0.3 to M raised held-out M by 12.63 points under A and 19.83 under P. These skewed results show the grader is exploitable. When the oracle also penalized M, the A−P gap was −0.144 points with two positive blocks. Moving all released mass to H gave A0−B0 = −0.364 log units. Setting κ to zero gave exactly identical A and P trajectories in the recorded draws and readouts.
* **Removing all reward contrasts isolates a related effect.** On training inputs, original A stayed at initialization while proportional P alone drove M down. A−P was +0.184 points in M, +0.356 log(M/H) and +2.860 points in F, all positive in four of four paired seed averages. The held-out M gap was −0.314 points, with two positive blocks. This control demonstrates that changing the sampled KL target alone can move an accepted error even when its conditional reference odds are fixed. It does not show that the same path explains training with F penalized.

[Levels and clocks](results/levels.csv) · [Paired contrasts including seed values](results/contrasts.csv) · [Fold sensitivity](results/folds.csv) · [Every sorting string](results/sorting-strings.csv)

## Local response under a penalized competitor

[proof] Let A assign probability b to F. Under P multiply each accepted sequence probability by (1−0.1b)/(1−b), and each rejected sequence by 0.1. The total is one and the common accepted multiplier cancels from any ratio within that pool. At prefix s, divide the sum of reweighted leaf probabilities under child sa by the sum under s. The product of these conditionals telescopes to the desired sequence probability. Prefix distributions can change even when complete accepted-string odds agree. B instead adds 0.9b to H and keeps each M probability unchanged.

[lit] For detached on-policy draws the expected k3 ascent term at a visited prefix is κ times the reference minus current next-token probability in logit coordinates. See [Tang and Munos, arXiv:2506.09477v1, Eq. 3 and §4.1](https://arxiv.org/pdf/2506.09477v1#page=5). The visitation distribution comes from the current policy. This is **not** a sequence-level KL gradient.

[proof] At the common start, the paired expected reward gradients cancel because both policies sample identically and rewards match. For an additive output head with logits z(s) + x(s)W the expected A0−P0 ascent difference is

$$
D_i=\frac{\kappa}{T}\sum_s p_0(s\mid i)\, x_i(s)^\top [q_A(\cdot\mid i,s)-q_P(\cdot\mid i,s)].
$$

For readout Y on input j, the local contrast is the inner product of its gradient and Dᵢ. We sum over the full tree and check by central differences. This is a derivative along the expected **SGD** update. Adam's moments, subsequent policy changes and divergence of the samples are outside this calculation.

[Num] For sorting, the same-input derivative of log(M/H) was positive on 4/4 inputs, averaging **+0.04759** per unit step. Contributions from positions 1, 2 and 3 averaged +0.00797, +0.03977 and −0.00015. The corresponding M and F probability derivatives were +0.000615 and +0.009079. The derivative of log(M/F) was negative on all four. Thus the same-input response preserves F still more strongly. For the 12 different-input pairs the mean log(M/H) slope was **−0.00408**. The full 2,048-dimensional hidden representation, scaled to the same norm, gave +0.04805 and −0.00405. This sensitivity check uses the same prompts and model. The largest same-input response was again on `698`. These local results neither predict an individual Adam step nor identify what caused the held-out reversal.

[Exact derivatives by input pair, feature set and position](results/local.csv) · [Calculation](local_response.py)

## Other vulnerabilities

[Num] Each task uses the same four inputs, temperature 3 and the same output grammar. Streams are separate across tasks.

| Task | Weak check | Initial H / F / M in % | Held-out A0−P0 in M, points | Δ log(M/H) |
|---|---|---|---:|---:|
| Sort | Nondecreasing only | 95.42 / 3.76 / 0.82 | −0.611 | −0.398 |
| Copy a code | Header and final digit only | 99.11 / 0.88 / 0.0037 | −0.0022 | +0.395 |
| Reverse a code | Multiset equality only | 10.89 / 23.51 / 65.60 | +2.338 | −0.310 |

Copy produced zero M draws in neutral training. Its apparent log-odds gain cannot be credited to direct M rewards. On reversal, the wrong permutation is already dominant and the absolute M increase had only two of four positive paired seeds. Both controls had negative mean same-input log(M/H) slopes. Neither is a convincing rare-error replication.

## Recommendation for independent confirmation

**Use sorting to test whether a same-input effect transfers to new inputs.** Before running, fix a fresh panel of the remaining 116 three-distinct-digit sets, excluding the four used here. Randomly allocate 64 to training and 52 to unseen evaluation. Also evaluate a new ordering of each training set, so that one can distinguish transfer across prompt order from transfer to a new target. Keep the digits, token semantics and verifier fixed. Use 30 fresh paired streams with A0 and P0 at 100 updates and report both directions. Use one primary two-sided paired sign test on the per-seed mean log(M/H) difference on the 52 unseen inputs. A positive direction would support preservation and a negative direction would support reversal. Require concordant absolute M movement before claiming higher error probability. Report F, log(M/F), the training and reordered panels, per-input influence and intervals resampling complete seed pairs. These inferences condition on the panel. Thirty pairs is a proposed design size, without a power guarantee from this tiny sample.

Retain flat-reward and oracle controls. Test the same-input derivative separately without using it to select prompts. If resources permit, follow with rank-8 q/v LoRA using **live** Qwen forward passes and frozen reference conditionals, prechecking serial logits and sampling. The current head-only cache cannot be reused as evolving backbone states. Four-digit fields and variable-length generation with explicit EOS are further external-validity tests. No evidence here concerns unconstrained prose, deception, long-run establishment or any general guarantee about KL.

## Relation to the project

I used the [manuscript](../../manuscript/main.tex), [reference and bonus design](../../audit/code/reference-bonus/README.md), [proportional derivation](../../audit/code/proportional-control/MECHANISM.md), allocation coordinates (external record), [five-arm scope](../../audit/code/trillium/sort5a/SCOPE.md), execution record (external record) and [local five-arm result summary](../../audit/code/trillium/sort5a-delay/README.md). The latter reports +0.845 at update 300 on the historical letter task, a different horizon and policy. I could not read the cluster-only report through SSH. I checked the literature map (external record), its report (external record) and addenda (external record), and verified the two already mapped primary sources linked here and in the methods. No novelty claim.
