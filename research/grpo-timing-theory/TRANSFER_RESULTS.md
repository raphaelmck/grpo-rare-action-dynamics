# CPU validation · preservation under proportional allocation

27 December 2026 · [Theory and notation](TRANSFER.md) · [Short handoff](TRANSFER_HANDOFF.md)

All figures below are **[num]**. A−P is the difference of per-input log odds of accepted errors M against the sole correct H, averaged over inputs and then paired training streams. Positive favors preservation under A. M probability differences use percentage points. All new runs used one fixed archived panel and its original projection unless explicitly stated. No GPU or new backbone inference.

## Evidence entering the analysis

* The [single-letter history](../../audit/code/trillium/sort5a-delay/README.md) had A0−P0 +1.298 on held-out log odds, 29/30 positive and +.0289 points in omission probability at update 600. Its proposed factorial (external record) measures subsequent growth and includes a separate history-by-bonus contrast. Neither is scored here.
* The [four-input generative pilot](../generative-grpo/README.md) had positive mean same-input raw slope, negative mean off-diagonal slope and −.398 held-out at update 100. In the [larger check](../sorting-transfer-check/README.md), the **planned sign test was inconclusive** (11/30 positive, two-sided p=.20049). Its mean was −.116. Unseen targets alone could not explain this since the actually visited training inputs averaged −.084. The archived [sampling controls](../sorting-transfer-check/diagnostic.txt) left a negative mean with flat rewards and conditional averaging over all prefixes. Keep these tests and endpoints unchanged.

## 1. Where did the sign go?

We read the [archived implementation](../generative-grpo/train.py) and replayed the same trained heads with neutral rewards H=M=0, F=−1.7. Qwen3-1.7B features are frozen. Each update samples one of 64 training inputs and eight length-three strings, using temperature-three base logits plus a shared projected 64×10 residual head. Reward advantages use sample standard deviation plus .0001. Tokenwise sampled k3 has κ=.1. Gradients average over group and length. Adam uses .003, (.9,.999), ε=1e−8 and zero initial moments. Evaluate at update 100 over 52 disjoint inputs, summing all 1,000 strings per input.

[Exact initial raw response](transfer_check.txt) per unit SGD rate, split by **source** prefix depth. Targets use the full sequence readout. Uniform source and target averages, excluding identical inputs in the middle column.

| Source token | Same input | Other training inputs | Unseen |
|---|---:|---:|---:|
| 1 | .029394 | .004040 | .002940 |
| 2 | .008170 | −.000361 | −.000296 |
| 3 | −.000162 | .000014 | .000025 |
| Total | .037402 | .003693 | .002669 |

Interference strongly attenuates the raw slope. Its average sign stays positive. In 65,536 independent matched first groups the estimated expected **tangent** of the actual first Adam direction per unit rate was +51.58 (MC SE .13) locally and +.378 (.013) on the unseen panel. Raw estimates .03752 (.00052) and .00273 (.00005) agree with enumeration. The tangent omits finite evaluation curvature. Neither estimate predicts 100 Adam steps.

[Exact decomposition](transfer_paths.txt) using the common initial policy. Linear uses actual endpoint weights, N is prefix normalization and J is redistribution within M. G = linear + N averages individual string log odds with baseline weights. Totals may differ by rounding.

| Condition | Linear | N | G | ΔJ | Total | M points |
|---|---:|---:|---:|---:|---:|---:|
| Archive 30, unseen | .03588 | .00805 | .04392 | −.15959 | −.11567 | −.3514 |
| Archive 30, training pool | .05635 | .00824 | .06458 | −.16267 | −.09808 | −.2147 |
| Archive 30, flat, unseen | .10398 | .08836 | .19235 | −.40781 | −.21546 | −1.1275 |
| Fresh 384, unseen | .03319 | .01116 | .04435 | −.08461 | −.04026 | −.1492 |

On the original unseen panel J averaged .63038 under A and .78998 under P. The excess under P outweighs the positive fixed-weight comparison. In the [six archived projections](transfer_verify.txt) G was positive (.0438 to .0758), ΔJ negative (−.215 to −.110), and every total negative. Shared streams and prompts preclude treating these as independent replications.

## 2. Predictions and decisions

Both records are local, timestamped **before the corresponding runs**, following exploratory work on the original 30 pairs. No external registration. Fresh training streams vary prompts and sampled digits, with shared uniform draws within pairs. Reported 95% intervals are pointwise percentile bootstraps of 10,000 resamples of whole pairs, RNG seed 128453, conditional on the fixed panel, model and projection. The rules scored signs and thresholds of sample means. Intervals describe their uncertainty. No tuning of the frozen studies or pooling of tests.

### [Scale record](TRANSFER_PREDICTIONS.md) · 384 fresh pairs

Seeds 8371001 + 10j, zero-based j. Scale the **trained** heads at inference only. [Per-stream results](transfer_fresh.csv).

| Readout | A−P mean [95% interval] | Positive pairs |
|---|---:|---:|
| Scale .075 | +.00198 [.00143, .00253] | 239 |
| Scale .45 | −.00235 [−.00676, .00215] | 182 |
| Full | −.04026 [−.05664, −.02364] | 156 |
| Full with fixed first-digit bucket weights | +.02542 [.01655, .03449] | 234 |
| Full with fixed leaf weights | +.04435 [.03483, .05386] | 256 |

* **Primary passed on point signs**, with the .45 sign unresolved statistically. Archive-based numerical calibration (+.00168, −.0202) substantially overstated the negative .45 result. No precise crossover estimate supported.
* **Secondary passed.** First-, second- and third-digit conditional KL differences were −.06568, −.01322 and −.00571. The first term alone exceeds the full negative contrast in magnitude. This localizes where the readout pools strings. It does not show that training only the first token would suffice.
* Post hoc accuracy check using the **fresh trained weights themselves**. The second-order approximation at full scale got 366/384 individual signs right versus 192/384 for the tangent. Mean absolute error fell from .14173 to .03728. The quadratic mean −.05842 still overshot. This checks a readout approximation, separate from forecasting training.

### [Shared direction record](TRANSFER_GEOMETRY_PREDICTIONS.md) · 192 different pairs

Seeds 8379001 + 10j. Use the unit vector e along the mean **training root** feature, whose unnormalized norm is .947 times an individual norm. The rank-one component eeᵀW contributes .002550 of the initial .002669 held-out raw slope. After fitting, evaluate the component and its complement separately at **every** prefix. The shared coordinate acts approximately like a common digit bias on roots. The residual can still transfer across inputs.

| Intervention | A−P mean [95% interval] | ΔJ |
|---|---:|---:|
| Ordinary fit, full head | −.01881 [−.04129, .00456] | −.06043 |
| Keep shared component only | −.03696 [−.05686, −.01644] | −.04744 |
| Drop shared component | +.01913 [.01170, .02688] | −.01024 |
| Align e to coordinate 1 before Adam training | +.01090 [−.00093, .02257] | −.03082 |
| Aligned minus ordinary | +.02971 [.00760, .05099] | +.02961 |

* **Component prediction passed.** With identical fitted weights and training draws, the two complementary readouts have opposite signs. Their nonlinear interaction, full minus both separate contrasts, was −.00098 [−.00651,.00450]. This is a readout intervention. Neither component is an independently trained model. The same two signs held retrospectively for every archived projection.
* **Rotation prediction failed.** A Householder map acts on all feature rows before retraining. The raw kernel and representable policies are unchanged. Despite a positive paired total shift, the redistribution shift +.029608 [−.00052,.05909] missed the required >.03. Do not claim a robust sign flip from rotation or exclusive mediation by redistribution. The absolute M difference shifted by −.020 points, opposite to the log-odds shift. [Results](transfer_geometry.txt) · [Paired values](transfer_geometry.csv).

## 3. Controls and rejected explanations

[Controls](transfer_control.txt) reuse the 192 streams above for stochastic comparisons. The deterministic control averages over every prompt, trajectory and group composition at each current policy, then updates once. For F count k in eight samples the absolute total F advantage divided by eight is
$$
w_k=\frac{k(8-k)}{64(\sqrt{k(8-k)/56}+.0001/1.7)} .
$$
Conditionally, each F draw has mean sequence score ∇log f and each accepted draw ∇log(1−f). Hence the expected neutral reward contribution is −E[w_k] ∇log[f/(1−f)] / 3 for binomial k with parameter f. Add κ/3 times the sum over current reaches of the reference-minus-current token score in logit coordinates. No gradients through the reach weights. Full-gradient Adam processes that average, distinct from expected sampled Adam.

| Neutral condition, 100 updates | Linear | N | ΔJ | Total (MC SE if sampled) |
|---|---:|---:|---:|---:|
| Full gradient SGD .003 | .000742 | .000036 | −.000480 | +.000299 |
| Full gradient SGD .03 | .004603 | .001526 | −.017950 | −.011820 |
| Full gradient Adam .003 | .066917 | .045409 | −.277270 | −.164944 |
| Sampled SGD .003 | .000722 | .000052 | −.000599 | +.000175 (.000019) |
| Sampled SGD .03 | .004848 | .002649 | −.024439 | −.016942 (.001876) |
| Adam .003, sampled rewards and prompt, exact KL average | .024047 | .010303 | −.045000 | −.010650 (.012007) |

* Drop negative **average** initial cross-input response as the explanation on this panel. Likewise drop any necessity of adaptive normalization, noisy KL, or novel targets. Full-gradient SGD reverses at the larger of two illustrative rates. Scalar SGD under rotation reproduced the same weights after mapping back to within 1.2×10⁻¹⁶ on the first 32 pairs at both rates.
* Do not equate step sizes across optimizers. Flat full-gradient Adam gave +.10893 versus −.21546 for the archived sampled flat Adam. The training law can change the sign. Averaging over all prompts changes more than the KL estimator alone. Nothing here identifies an exclusive training mechanism for why P redistributes more.
* The strongest portable statement concerns the log-odds readout. Single-letter LoRA lacks this particular pooling channel. A claim that replacing the head with LoRA restores transfer would require a matched same-output experiment.

## Reproduction

Run from this directory in the project environment with the existing private cache. Python 3.12.13 and NumPy 2.5.5 here. The scripts import the original read-only sampling, gradient and tree functions and write only derived results here. No feature or checkpoint files are redistributed.

```bash
set -eu
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
shasum -a 256 -c transfer_inputs.sha256
for step in check paths geometry control verify
do
  ../../.venv/bin/python -B "transfer_${step}.py" > "transfer_${step}.txt"
done
shasum -a 256 -c transfer_replay.sha256
```

[Verification](transfer_verify.txt) confirms the first-digit diagnostic by direct summation, the quadratic coefficient by finite differences (max error 9.4×10⁻⁹), full gradients against a detached scalar surrogate (directional errors below 4×10⁻¹²), neutral and flat archive weights within 10⁻¹² and all six archived projections' per-input contrasts within 10⁻¹¹. The last hash check targets identical local numerical environments. Floating point or sampling differences on other platforms can change stream-level outputs.
