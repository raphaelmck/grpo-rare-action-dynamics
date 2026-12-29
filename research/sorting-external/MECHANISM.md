# What changes when many strings count as one error?

[Report](README.md) · [Raw components](results/components.csv) · [First step](results/first.csv) · [Oracle interventions](results/sensitivity.csv)

## Treatment and initial direction

[proof] Work within a prompt. Let H be its single correct answer, F the set rejected by the weak verifier, M all other accepted answers. Let the initial policy A give F mass b. P multiplies A by .1 on F and by (1 − .1b)/(1 − b) elsewhere. The new mass is .1b + 1 − .1b = 1. Every pair of accepted leaves keeps its reference odds. Summing descendant masses gives the appropriate reference conditionals at all prefixes. This operation never changes the initial sampling law.

[lit] For detached on-policy sampling, the expected k3 ascent gradient at a given prefix in logit coordinates is κ(q − p), with q the reference. See Tang & Munos, [arXiv:2506.09477v1, Eq. (3), Appendix A and §4.1](https://arxiv.org/abs/2506.09477v1), as indexed in the workspace map (external record). Prefix visitation follows the policy. There is no assumption of a sequence-level KL potential. The one-update convention follows the earlier methods (external record) and [proportional-control derivation](../../audit/code/proportional-control/MECHANISM.md).

[proof] At the common start, reward updates cancel in expectation. With Jacobian J of the scaled logits with respect to the trainable parameters and T generated tokens, the expected A−P ascent difference for input i is

$$
D_i=\frac{\kappa}{T}\sum_s p_0(s\mid i)J_{is}^{\top}
       (q_A(\cdot\mid i,s)-q_P(\cdot\mid i,s)).
$$

The first-order response of a readout Y on j per unit SGD step is the dot product of its gradient with this vector. For a residual head the Jacobian acts by matrix multiplication with the projected feature. For LoRA we use reverse-mode products. These slopes depend on units and parameter dimension. Only their signs and within-parameterization magnitudes are readily interpretable.

For one letter decision let c = m/(h+m) at initialization, where h and m are its H and M probabilities. In role order the expected A−P logit gradient is .9κb (−(1−c),1,−c). A trainable three-column head converts the same-prompt log(M/H) slope to .9κb times the squared feature norm times (1−2c), positive if h exceeds m. Across prompts this dot product compares **letter** coordinates after different permutations. Neither the sign nor the magnitude need transfer. In particular a perfectly balanced panel with identical features and balanced H and M letter counts has identically zero mean log-odds change for any shared head update. Absolute probabilities still depend on softmax curvature.

## An exact accounting of aggregate error odds

[proof] Let p be any later policy with full support. Write m for its total M probability and h for its H probability. Write w for its conditional distribution within M, and use subscript 0 for the start. Let

$$
d_y=\log(p_y/p_{0y}),\quad
L=\sum_{y\in M}w_{0y}d_y-d_H,\quad
C=\log\sum_{y\in M}w_{0y}e^{d_y}-\sum_{y\in M}w_{0y}d_y .
$$

Then the change in log(m/h) is L + C. Indeed, the sum inside the logarithm equals m/m₀. Substituting wᵧ = pᵧ/m gives C = KL(w₀ ‖ w) ≥ 0. Equality holds if all M log changes agree. This KL is an evaluation identity and uses no training reference penalty. L is the average change in individual log odds against H using the initial weights. C is exactly the log gap between arithmetic and geometric aggregation of the M likelihood ratios.

At the start C has zero derivative. For d = εv, expanding the log of the weighted exponential sum gives C = ε² Var under w₀ of v divided by two, plus O(ε³). A positive infinitesimal contrast in L can be outweighed at finite steps when C grows more for P. A single M has C identically zero. This argument imposes no sign on L and gives no universal threshold. At a fixed time and input the condition for positive A−P is exactly L_A − L_P > C_P − C_A. The same holds for aligned averages. This is accounting, not an identification of how training created the gap.

[num] The [480 streams](results/components.csv) gave L = −.21862 under A and −.25327 under P, with C = .66369 and .74065. This leaves A−P = +.03465 − .07696 = −.04231. The 30 earlier streams gave +.04392 − .15959 = −.11567. Their total was reproduced directly from the archived weights. The analogous 120 flat-reward pairs gave +.17918 − .37405 = −.19487. On the original 60 exploratory pairs, reducing Adam's learning rate by ten yielded +.00492 − .00583 = −.00091. Plain SGD at .003 gave +.00069 − .00049 = +.00020. Those comparisons change effective step sizes. They cannot assign the effect to adaptive preconditioning alone.

## A reversal on the very first step

[num] Across 480 matched first groups the mean sampled raw slope on the unseen panel was +.00271, close to the exact +.00267. Linearizing the actual Adam move gave +.00064 [−.00023, +.00150]. Evaluating that move gave +.00139 − .00506 = −.00366. Of 480 groups, 381 contained only H. A stays fixed on such a first group. P generally moves because its reference differs. In those groups the mean finite contrast was −.00426. With any F it was +.00064 in 84 groups. The other 15 had M and no F, averaging −.01258. These strata describe a shared draw before divergence.

[proof] Conditional on eight H draws the source weights are proportional to hᵢ⁸ under uniform prompt sampling. The single sampled update is deterministic for each i. It can therefore be integrated over the entire 64-source panel without simulation.

[num] This event has probability .78056. [Exact enumeration](results/all-H.csv) gives a positive +.0000895 log contrast at one tenth of the first Adam step, +.0000335 at one quarter, −.000570 at half and −.003714 at full size. The full movement consists of +.002276 in L and −.005990 in C. Absolute M contrasts were negative at all four nonzero scales. The conditional calculation concerns the first update only.

## Controlled intervention on the aggregation rule

[proof] Start from the same raw autoregressive head p at every step. For each of the following oracle policies use raw H and F leaf scores pᵧ. Replace all M scores by w₀ᵧ S, normalize the entire tree and recover its token conditionals by descendant sums.

* Arithmetic uses S = m. This fixes conditional M proportions at w₀ while exactly retaining raw H/F/M probabilities at a fixed head.
* Geometric uses S = m₀ exp(Σ w₀ᵧ dᵧ) = m exp(−C). This removes the raw aggregation gap from the log odds. The common normalizer cancels in M/H.

Both maps return the base policy at initialization. Their derivatives there agree because C and its derivative vanish. The two maps have identical first sampled gradients at a shared draw in exact arithmetic. Later trajectories can diverge. In both, sharing extends through the entire tree and tokenwise k3 remains active. All 1,000 strings retain positive probability. [Implementation](tied.py) differentiates through every sum and normalization. [Independent tests](validate.py) check random noninitial logits against Torch, equality of both initial Jacobian products, original arithmetic masses, and the zero-KL and live-gradient checks. This intervention uses the oracle and is unsuitable as an ordinary policy class. The free policy has a different initial Jacobian from the two constrained policies.

[num] On 240 pairs the geometric and arithmetic maps produced held-out log contrasts of +.02838 and −.03611. Their paired difference was +.06448 [.03920, .08969]. Both constrain error composition identically. Thus freezing composition alone does not ensure preservation. The test attributes the change to how the **raw** M scores enter the constrained policy and gradient, including all resulting training feedback. It does not isolate a natural indirect effect on the unconstrained path. With flat rewards the difference was +.42563 [.39604, .45624]. In the six overlapping reordered splits the point estimates for geometric minus arithmetic were +.022 to +.121. Two individual intervals crossed zero.

## Absolute errors use another average

[proof] For averaging over seed and prompt, log E[m] equals E[log(m/h)] + E[log h] + (log E[m] − E[log m]). The final Jensen gap is nonnegative within each arm. Its A−P difference has no sign restriction. [Tables](results/scales.csv) split it exactly into a seed gap within each prompt and a gap across prompt means.

[num] For the historical frozen-head panel at 300, +.00356 in mean log odds and +.00037 in mean log H combined with −.00820 and −.01073 in these two gaps to give −.01499 in log mean M. For the geometric intervention, +.02838 and +.00004 combined with −.01255 and −.04375 to yield −.02788. A log-odds win alone cannot support a claim about higher absolute accepted-error incidence.
