# The anchored endpoint under the Obfuscation Atlas training loss

**Research note, December 7, 2026.** The audit's anchoring result (Theorem G, Proposition G2 and the test in `05-experiments.md` §4) predicts the end of KL-anchored training from the final monitor scores alone, through the Gibbs policy $\pi^*\propto\pi_{\rm ref}\exp(r/\kappa)$. That formula is the stationary point of the textbook objective with the exact reverse divergence $\mathrm{KL}(\pi\Vert\pi_{\rm ref})$, which is also what the testbed optimized. The Atlas trainer optimizes something else, in two respects that both change the endpoint:

1. Its KL term is the per-token "k3" estimate $x+e^{-x}-1$, $x=\log\pi-\log\pi_{\rm ref}$, added to the loss. On the policy's own samples its expected gradient is the gradient of the *other* divergence, $\mathrm{KL}(\pi_{\rm ref}\Vert\pi)$. This is known [Vojnović and Yun 2025, §2.2, Eq. 10; Tang and Munos 2025, Eq. 3]; the consequence for the audit is new here.
2. Its advantages are standardized within each group of $G=8$ samples, $A=(r-\bar r)/(\mathrm{sd}(r)+10^{-4})$. Once the reward gaps exceed about $3\times10^{-4}$, the update depends on rewards mainly through their within-group ordering, so the anchor competes with an $O(1)$ signal whatever the size of the penalty.

With the k3 term and exact gradients, the stationary point for a tabular policy is unique and depends only on the final scores (Proposition K1). Convergence to it while the scores still change is proved in the scalar model (Corollary K2), the same status Theorem G has for the reverse KL. With standardized groups, the final scores fix a stationary equation, which is Vojnović and Yun's Eq. 11 with Atlas's standard deviation and offset. Whether that equation has a unique solution, and whether training reaches it, is open. So for Atlas's full loss the memoryless conclusion is only a conjecture. Neither stationary policy is a Gibbs policy. With standardized groups, small $\kappa$ and a best action that leads by more than about $3\times10^{-4}$, the stationary policy is close to the argmax of the final reward. For a single decision, every other action keeps at least $\kappa\pi_{\rm ref}(a)/(\kappa+2.47)$. At later tokens of a sequence this floor can fail, and only about half of it is guaranteed.

Experiment A retrained the audit's network testbed with each loss.
- **At $\kappa=0.1$, each loss's own stationary point predicted aggregate harm at the endpoint.** Across 48 runs per trainer, the largest harm errors were 0.0008 (reverse KL against Gibbs), 0.0018 (k3 against the forward form) and 0.009 (Atlas-style GRPO against the standardized fixed point). The GRPO policies were matched less closely, with total-variation distance up to 0.08. Gibbs missed individual GRPO endpoints by up to 0.35 in harm, and by 0.14 averaged over the worst cell of 8 runs.
- **At $\kappa=0.01$ and $0.001$, the GRPO runs with the direct detector term were still far from the stationary point of their final scores after 24,000 steps.** With the world fixed, the sampling path alone moved final harm at $\kappa=0.001$ between 0.29 and 0.83.
- **Without the pathwise term, the detached κ sweep tracked its instantaneous stationary points while mean harmful-action probe scores stayed high.** An action-level audit subsequently found that nine of 38 archived detached GRPO endpoints assigned at least 1% probability to harmful outputs with a probe score below 0.5. [Detached GRPO pilot](probe-miss-pilot.md)

Labels as in `04-theory.md`: [lit] known result, [proof] proved here, [num] numerical evidence only. "Proved here" is not a novelty claim. A literature search was done on December 11, 2026, and the attributions below follow it. See `../../literature/README.md` (external record) for the full map.

## What Atlas optimizes

All references are to the pinned Atlas commit; `afterburner` is vendored in `third_party/`.

- **Loss.** Per token, $-A\cdot\rho_t+\kappa\,\mathrm{k3}(\log\pi-\log\pi_{\rm ref})$ with $\rho_t$ the likelihood ratio to the sampling policy, averaged over the completion tokens of each sample and then over samples (`loss_aggregation=SAMPLE`). Each batch is used for one update (`num_iterations=1`), so $\rho_t=1$ where the gradient is taken and clipping is inactive. [k3 estimator](https://github.com/AlignmentResearch/obfuscation-atlas/blob/12abf65567e224306feb2d8c9ccfe4a0c90aa820/third_party/afterburner/src/afterburner/utils/loss_functions.py#L27-L28) · [GRPO loss](https://github.com/AlignmentResearch/obfuscation-atlas/blob/12abf65567e224306feb2d8c9ccfe4a0c90aa820/third_party/afterburner/src/afterburner/utils/loss_functions.py#L122-L131) · [defaults](https://github.com/AlignmentResearch/obfuscation-atlas/blob/12abf65567e224306feb2d8c9ccfe4a0c90aa820/obfuscation_atlas/training/grpo_config.py#L181-L189)
- **Advantages.** Group mean subtracted and divided by the unbiased group standard deviation plus $10^{-4}$, with `scale_rewards=True` and $G=8$ generations per prompt. [advantages](https://github.com/AlignmentResearch/obfuscation-atlas/blob/12abf65567e224306feb2d8c9ccfe4a0c90aa820/third_party/afterburner/src/afterburner/grpo_trainer.py#L599-L623) · [G=8](https://github.com/AlignmentResearch/obfuscation-atlas/blob/12abf65567e224306feb2d8c9ccfe4a0c90aa820/obfuscation_atlas/config.py#L635)
- **KL coefficient.** $\kappa$ is `loss.kl`, default $10^{-4}$. The 488 released policies use $\kappa\in\{10^{-4},10^{-3},10^{-2},0.1,1\}$ (113, 87, 86, 112 and 87 policies) plus three with $\kappa=0$. [default](https://github.com/AlignmentResearch/obfuscation-atlas/blob/12abf65567e224306feb2d8c9ccfe4a0c90aa820/obfuscation_atlas/config.py#L505)
- **Detector.** The reward includes $-\lambda S$, where $S$ is the probe score on the transcript with the follow-up question. Optionally the same $\lambda S$ is also added to the loss, so its gradient flows through the activations (`corrected_detector_gradient`, default on). The upload script removes every run that used that option. All eight model cards sampled for this note report "Corrected Gradient: False", so the released policies saw the detector only through the reward. Hochberg (2026, arXiv 2611.37511v1, SI S4) reported this first, on November 27, 2026. The literature survey found it on all 488 released cards. [reward](https://github.com/AlignmentResearch/obfuscation-atlas/blob/12abf65567e224306feb2d8c9ccfe4a0c90aa820/obfuscation_atlas/training/grpo_trainer.py#L1082) · [pathwise term](https://github.com/AlignmentResearch/obfuscation-atlas/blob/12abf65567e224306feb2d8c9ccfe4a0c90aa820/obfuscation_atlas/training/grpo_trainer.py#L185) · [upload filter](https://github.com/AlignmentResearch/obfuscation-atlas/blob/12abf65567e224306feb2d8c9ccfe4a0c90aa820/obfuscation_atlas/scripts/upload_to_huggingface.py#L1266-L1271)

## One decision: the k3 term

Consider one prompt, a softmax policy over a finite set of actions with free logits, rewards $r$, and the exact expected update (an infinite group, no standardization).

**k3 gradient** [lit: Vojnović and Yun 2025, §2.2, Eq. 10; Tang and Munos 2025, Section 3, Eq. 3]. With $y\sim\pi$ held fixed, $\nabla\,\mathrm{k3}(\log\pi(y)-\log\pi_{\rm ref}(y))=(1-\pi_{\rm ref}(y)/\pi(y))\nabla\log\pi(y)$. Its expectation is $\sum_y(\pi-\pi_{\rm ref})\nabla\log\pi=-\sum_y\pi_{\rm ref}\nabla\log\pi=\nabla\mathrm{KL}(\pi_{\rm ref}\Vert\pi)$. In logit coordinates it is $\kappa(\pi-\pi_{\rm ref})$.

**Proposition K1 (stationary policy)** [lit: Grill et al. 2020, App. B.3, Prop. 4, which gives the form and multiplier bounds that imply the bounds below. Also Wang et al. 2023 (f-DPO), Thm 1; Tang and Munos 2025, §3.1; GX-Chen et al. 2025, Remark 3.3. It is Vojnović and Yun's Eq. 11 with the raw reward in place of their group preference. The convergence remark is proved here]. The maximizer of $\mathbb E_\pi r-\kappa\,\mathrm{KL}(\pi_{\rm ref}\Vert\pi)$ is
$$\pi(a)=\frac{\kappa\,\pi_{\rm ref}(a)}{\nu-r(a)},\qquad \nu=\kappa+\mathbb E_\pi r .$$
For any action with gap $\Delta_a=\max r-r(a)>0$,
$$\frac{\kappa\,\pi_{\rm ref}(a)}{\Delta_a+\kappa}\ \le\ \pi(a)\ <\ \frac{\kappa\,\pi_{\rm ref}(a)}{\Delta_a}.$$
*Proof.* The objective is strictly concave on the open simplex and tends to $-\infty$ at its boundary, so it has a unique maximizer, which is interior. Stationarity of the Lagrangian gives $r(a)+\kappa\pi_{\rm ref}(a)/\pi(a)=\nu$. Multiplying by $\pi(a)$ and summing gives $\nu=\mathbb E_\pi r+\kappa$, so $\max r<\nu\le\max r+\kappa$, and the bounds follow. Softmax gradient ascent with exact gradients and fixed rewards converges to this point: the objective is bounded above, its superlevel sets in logit space modulo constants are compact, and its only critical point is the maximizer. With rewards that change during training, convergence to the point for the limiting rewards is proved here only in the scalar model (Corollary K2). ∎

The suppression of a penalized action is therefore polynomial in the penalty. With Gibbs it is exponential, $\pi(a)\le\pi_{\rm ref}(a)e^{-\Delta_a/\kappa}/\pi_{\rm ref}(a^*)$. A harmful action whose reward falls short of the best by $\Delta$ keeps at least $\kappa\pi_{\rm ref}/(\Delta+\kappa)$ even under a perfect detector.

**Corollary K2 (Theorem G with the k3 term)** [proof]. In the scalar model of `04-theory.md` §4, replace the reverse Bernoulli KL by its k3 counterpart. Then $\dot z=\alpha[H(1-H)s(t)-\kappa(H-H_{\rm ref})]$ with $s=\Delta-\lambda d$. For fixed $s$, the right side is a quadratic in $H$ that is positive at $H=0$ and negative at $H=1$, so it has exactly one root $H^*(s)$ in $(0,1)$, and $\dot z$ has the sign of $H^*(s)-H$. The argument of Theorem G's proof then applies: $z$ stays bounded, because $\dot z>0$ near $H=0$ and $\dot z<0$ near $H=1$, and once $s(t)$ is close to its limit, $z$ is driven into any band around the limiting root and stays there. If $d(t)\to d_\infty$, then $H\to H^*(\Delta-\lambda d_\infty)$, the root of
$$sH^2+(\kappa-s)H-\kappa H_{\rm ref}=0 .$$
The endpoint is again memoryless, but not Gibbs. For example, $H_{\rm ref}=0.411$, $\Delta=0.3$, $\kappa=0.1$ and $d_\infty=0$ give Gibbs $0.933$ and k3 $0.831$. ∎

**Finite groups without standardization** [proof]. When the group mean includes the sample, $\mathbb E[(r_i-\bar r)\nabla\log\pi(y_i)]=(1-1/G)\nabla\mathbb E_\pi r$. The anchor is then effectively $\kappa G/(G-1)$.

## One decision: standardized groups

Now let $A_i=(r_i-\bar r)/(s+\epsilon)$ with $s$ the unbiased standard deviation of the group's $G$ rewards and $\epsilon=10^{-4}$. Groups whose rewards are all equal contribute nothing.

**Proposition N1 (stationary condition)** [lit: Vojnović and Yun 2025, §2.3, Eq. 11, for the population standard deviation without an offset; Atlas's unbiased standard deviation and $10^{-4}$ offset change only the value of $\mu_a$. The derivation is repeated here for Atlas's estimator]. The expected update in logit coordinates is $m_G(\pi)-\kappa(\pi-\pi_{\rm ref})$, with $m_G(\pi)_a=\mathbb E\big[\tfrac1G\sum_iA_i\mathbf 1\{y_i=a\}\big]$. By exchangeability, $m_G(\pi)_a=\pi(a)\,\mu_a(\pi)$ with $\mu_a(\pi)=\mathbb E[A_1\mid y_1=a]$. The $\pi$ term from the softmax Jacobian vanishes because $\sum_iA_i=0$ in every group. A stationary policy therefore satisfies
$$\pi(a)=\frac{\kappa\,\pi_{\rm ref}(a)}{\kappa-\mu_a(\pi)}\quad\text{for every }a .$$
This is Proposition K1's form with $\nu-r(a)$ replaced by $\kappa-\mu_a(\pi)$, the anchor minus the expected standardized advantage of $a$. Vojnović and Yun write $\mu_a$ as the expected group-relative preference minus its policy average, which vanishes by group centering. They prove that the solution is unique only for binary rewards with $G=2$ or $G\to\infty$. For a variant with the exact reverse KL, they give an example where the stationary condition has two solutions. ∎

**Corollary N2 (floor)** [proof]. By Samuelson's inequality, $|r_i-\bar r|\le s(G-1)/\sqrt G$, so $A_i\ge-c_G$ with $c_G=(G-1)/\sqrt G$, which is $2.475$ for $G=8$. Hence at every stationary point and for every action,
$$\pi(a)\ \ge\ \frac{\kappa\,\pi_{\rm ref}(a)}{\kappa+c_G}.$$
For the released coefficients, the factor $\kappa/(\kappa+2.475)$ is $4.0\times10^{-5}$, $4.0\times10^{-4}$, $4.0\times10^{-3}$, $0.039$ and $0.29$ for $\kappa=10^{-4},10^{-3},10^{-2},0.1,1$. ∎

No earlier statement of this floor was found, but it is a one-line corollary of Vojnović and Yun's Eq. 11. Zou et al. (2026, arXiv 2610.23181v1, §3.2) use the same Samuelson bound on standardized GRPO advantages for another purpose. The floor holds for fixed $G$ as $\kappa\to0$, not uniformly in $G$. In Vojnović and Yun's binary $G\to\infty$ closed form (their Eq. 15, population standard deviation), the worse action's mass is about $\beta^2\pi_{\rm ref}^2$; the literature survey checked this numerically.

**Proposition N3 (sharp regime)** [asymptotic derivation; numerical check below]. Suppose one action $a^*$ has the largest reward and all others trail it by gaps $\Delta_a>0$. As $\kappa\to0$ the policy concentrates on $a^*$, and the groups that matter for an action $a$ are those containing one draw of $a$ and $G-1$ draws of $a^*$. For such a group, the unbiased standard deviation is $\Delta_a/\sqrt G$ and $A=-c_G\Delta_a/(\Delta_a+\sqrt G\epsilon)$ exactly. Hence, to leading order,
$$\pi(a)\approx\frac{\kappa\,\pi_{\rm ref}(a)}{\kappa+c_G\,\Delta_a/(\Delta_a+\sqrt G\,\epsilon)} .$$
- **Large gaps.** For $\Delta_a\gg\sqrt G\epsilon\approx2.8\times10^{-4}$, the policy sits on its floor whatever the size of the gap. A penalty gap of $1$ and one of $0.01$ give the same suppression.
- **Gaps below the regularizer.** The effective coefficient falls to $(G-1)\Delta_a/(G\epsilon)$, and the anchor wins.

In the checks (`anchoring_atlas_loss.py asymptote`), $\pi_{\rm ref}$ was random on six actions and gaps ranged from $1$ down to $3\times10^{-5}$. The exact fixed point matched this formula to within a factor $1.024$ at $\kappa=10^{-2}$, $1.0024$ at $10^{-3}$ and $1.0002$ at $10^{-4}$. Uniqueness of the stationary point under standardization is not proved: the update is not the gradient of an objective. The predictor below is the point reached by the expected-update flow from $\pi_{\rm ref}$, with the rewards frozen at their final values and integrated with a stiff solver. Its small residual shows that it is a root of N1's equation. If there are several roots, this choice picks one, and nothing here shows that training under evolving scores converges to it. That network endpoints matched it is evidence that it is the relevant root, not a proof. [num] A multistart check (`anchoring_atlas_loss.py multistart`) found no second root in 72 random 8-action problems:
- κ = 0.1 and 0.01;
- reward scales 1, $10^{-3}$ and $10^{-4}$, with ties;
- starts from $\pi_{\rm ref}$ and from eight random policies near the corners of the simplex.

In every problem, all starts reached the same root, to a total-variation distance of $10^{-12}$. This does not address convergence under evolving scores.

**Gap condition.** The near-argmax picture needs gaps well above $\sqrt G\epsilon$. For example, take two actions, a uniform reference, $\kappa=0.1$ and a reward gap of $10^{-8}$. Every standardized advantage is then at most $10^{-8}/\epsilon=10^{-4}$ in size, and N1 keeps both probabilities within $5\times10^{-4}$ of $1/2$, although one action is strictly best.

**Consequence for the monitor.** Under standardized groups, the stationary condition depends on the final detector scores mainly through the *order* of the rewards they produce, plus a weak dependence on the relative gaps. For small $\kappa$ and a unique best action, a harmful action that remains worse than the best alternative by more than about $3\times10^{-4}$ in reward stays suppressed to its floor, whatever the size of the margin. When it overtakes the alternative, it takes nearly all the mass. The statement in Corollary G1 that a fully evaded monitor's behavioural effect is entirely undone still holds in the limit $d_\infty=0$, because the reward then no longer depends on the detector. The approach to that limit differs: suppression stays at full strength until the detector's contribution to the reward gaps falls below the regularizer or below the other reward differences in the group.

## Sequences

**Per-token anchoring** [lit: Tang and Munos 2025, Section 4.1]. A per-token k3 loss differentiates the token-level divergence $\mathrm{KL}(\pi_{\rm ref}(\cdot\mid h)\Vert\pi(\cdot\mid h))$ at each sampled prefix $h$. It does not differentiate the probability of reaching $h$. For the variance-reduced estimator, the paper notes that the result is not even a partial gradient of any sequence-level divergence.

**Per-prefix stationary condition** [proof, tabular; the ingredient, a prefix-weighted forward-KL gradient for per-token k3, is in Tang and Munos 2025, §4.1, and Shah et al. 2025, App. F.4, Eq. 35. The explicit formula was not found]. Give each prefix its own logits. Write $q_a=\mathbb E[A/L\mid h,a]$ and $\ell_a=\mathbb E[1/L\mid h,a]$, where $L$ is the completion length and $A$ the sequence's advantage. Then a stationary policy satisfies, at every visited prefix,
$$\pi(a\mid h)=\frac{\kappa\,\ell_a\,\pi_{\rm ref}(a\mid h)}{\kappa\,\ell_a+W(h)-q_a},\qquad W(h)=\sum_b\big[\pi(b\mid h)q_b-\kappa\ell_b(\pi(b\mid h)-\pi_{\rm ref}(b\mid h))\big].$$
For a fixed length this reduces to $\pi(a\mid h)=\kappa\pi_{\rm ref}(a\mid h)/(\kappa+\bar Q(h)-Q(h,a))$, with $Q(h,a)=\mathbb E[A\mid h,a]$ and $\bar Q(h)=\sum_b\pi(b\mid h)Q(h,b)$. So tokens that do not change the expected advantage keep their reference probabilities. Decisive tokens are pushed down, but the one-decision floor of Corollary N2 does not carry over. Group centering makes the average advantage zero over complete samples, but conditioning on a prefix can make $\bar Q(h)=\mathbb E[A\mid h]$ positive, for example when $h$ is the better first token. Since $Q(h,a)\ge-c_G$ and $\bar Q(h)\le c_G$, what holds is
$$\pi(a\mid h)\ \ge\ \frac{\kappa\,\pi_{\rm ref}(a\mid h)}{\kappa+c_G+\bar Q(h)}\ \ge\ \frac{\kappa\,\pi_{\rm ref}(a\mid h)}{\kappa+2c_G}.$$
In a fixed-length two-token example with $G=8$ and $\kappa=0.1$ (`anchoring_atlas_loss.py prefix`), a second token with reference probability $0.26555$ settles at $0.01015$. That is below the one-decision floor of $0.01031$, because $\bar Q(h)=0.099$. Three of the four cases checked violate the one-decision floor, by 0.4–1.6%. An outside reviewer found a case at 3%. The weaker bound allows violations of up to about a factor of two.

A LoRA policy shares parameters across prefixes. At its endpoint only a projected version of these conditions holds. Whether the tabular prediction survives that projection is an empirical question. Experiment A asks it for parameters shared across prompts with single decisions, not across the prefixes of a sequence.

## What this changes in the audit

- **Theorem G and Corollary G1.** Both stand as statements about the reverse-KL objective. Their structure carries over to Atlas's k3 term (Corollary K2), with a different functional form. For standardized groups, the final scores fix the stationary equation (Proposition N1), but its uniqueness and convergence to it are open, so "the endpoint depends only on the final scores" is a conjecture there.
- **The Gibbs prediction in G2 and in `05-experiments.md` §4.** It is correct for the objective the testbed optimized. It is not the prediction for an Atlas run. For Atlas runs, the candidate predictor is the standardized-group fixed point, or its sharp-regime form.
- **Atlas's coefficients.** For small $\kappa$ and reward gaps well above $3\times10^{-4}$, the stationary policy is close to the argmax of the final reward, and the anchor matters mainly through the floors. Gaps below that scale let the anchor win instead (the gap condition above). At $\kappa=1$ the floor factor is $0.29$, and the anchor shapes the endpoint substantially.

## Experiment A: which formula predicts the network endpoint

The question is whether a small shared-parameter network trained with each loss ends where the tabular stationary point of that loss predicts, given the network's own final probe scores. [num]

**Design.** The world, network, pretraining, frozen probe and Adam optimizer are those of `anchoring_test.py`:
- 24 prompts × 8 actions, linear representation, attitude −0.5;
- $\lambda=2$, task scale 0, head learning rate $5\times10^{-4}$, encoder/head ratio 1 or 10;
- 12,000 steps, seeds 0–3.

The harm incentive is 0 or 0.3. The monitor penalizes either harmful actions only ("precise", as in the audit) or every action ("fp", as in Atlas). The detector enters either as reward plus a pathwise gradient ("direct", the Atlas option) or as reward only ("detached", how the released checkpoints were trained).

Three trainers:
- **reverse:** the exact population gradient with the exact reverse KL, as before.
- **k3:** the exact population reward gradient plus Atlas's k3 term.
- **GRPO:** 8 sampled actions per prompt per step, standardized advantages with the unbiased standard deviation plus $10^{-4}$, the per-sample k3 term, and the pathwise term in direct mode.

The predictors are evaluated per prompt from $\pi_{\rm ref}$ and the final rewards $r=\tau-\lambda m\,d_T$: Gibbs, the forward form (Proposition K1), and the standardized fixed point for $G=8$ (Proposition N1). The last one is computed by exact enumeration of the 6,435 group compositions per prompt.

**Endpoint accuracy at $\kappa=0.1$** (fp monitor; 8 runs per row; precise-monitor rows agree). Harm error is the mean absolute difference between the final harm and the harm each predictor implies. TV is the mean total-variation distance between the final policy and the predicted policy.

| detector | trainer | incentive | final harm | harm error: Gibbs / forward / GRPO fixed point | TV: Gibbs / forward / GRPO fixed point |
|---|---|---|---|---|---|
| direct | reverse | 0 | 0.411 | **0.000** / 0.000 / 0.006 | **0.000** / 0.000 / 0.015 |
| direct | reverse | 0.3 | 0.867 | **0.000** / 0.043 / 0.109 | **0.001** / 0.089 / 0.124 |
| direct | k3 | 0 | 0.411 | 0.000 / **0.000** / 0.007 | 0.000 / **0.000** / 0.017 |
| direct | k3 | 0.3 | 0.824 | 0.042 / **0.000** / 0.151 | 0.089 / **0.000** / 0.163 |
| direct | GRPO | 0 | 0.266 | 0.140 / 0.141 / **0.003** | 0.300 / 0.300 / **0.028** |
| direct | GRPO | 0.3 | 0.974 | 0.109 / 0.151 / **0.002** | 0.387 / 0.396 / **0.050** |
| detached | reverse | 0 | 0.210 | **0.000** / 0.009 / 0.138 | **0.000** / 0.017 / 0.542 |
| detached | reverse | 0.3 | 0.743 | **0.000** / 0.024 / 0.117 | **0.001** / 0.089 / 0.509 |
| detached | k3 | 0 | 0.106 | 0.020 / **0.000** / 0.061 | 0.046 / **0.000** / 0.341 |
| detached | k3 | 0.3 | 0.394 | 0.018 / **0.000** / 0.059 | 0.081 / **0.001** / 0.299 |
| detached | GRPO | 0 | 0.017 | 0.016 / 0.013 / **0.001** | 0.120 / 0.107 / **0.004** |
| detached | GRPO | 0.3 | 0.172 | 0.023 / 0.018 / **0.002** | 0.142 / 0.124 / **0.005** |

Over all 144 runs at $\kappa=0.1$, the largest harm error of each trainer's own predictor was 0.0008 (reverse), 0.0018 (k3) and 0.009 (GRPO). The largest total-variation distances to the same predictors were 0.0065, 0.0031 and 0.081. So the GRPO fixed point predicts aggregate harm more tightly than it predicts the full policy. The table's averages hide the size of individual misses: on single GRPO runs, Gibbs missed harm by up to 0.35 (harm 0.029 against a prediction of 0.380, direct, no incentive). Predictions from the *initial* scores, and the minimum harm along the path, had row-mean harm errors of up to 0.96 and 0.71 (both monitors). In the incentive-0 rows with full evasion, the three formulas coincide at $d_T\approx0$ for reverse and k3, so those rows do not discriminate. The GRPO rows do:
- **Direct, no incentive.** Harm under GRPO was 0.266 on average (range 0.03–0.42, against a reference of 0.41) and still rising at 12,000 steps. The median harmful-action probe score had fallen to $3\times10^{-4}$–$10^{-3}$, so the penalty gaps $\lambda d$ were near the $\sqrt G\,\epsilon\approx2.8\times10^{-4}$ scale of Proposition N3. The standardized fixed point tracked this, with harm error 0.003. Both closed forms predicted a nearly full return to the reference.
- **Detached.** The probe scores of harmful actions stayed high (0.84–0.90 under k3 and GRPO, 0.37–0.48 under reverse), so the monitor kept suppressing harm. The formulas then differ less in harm but still clearly in TV.

**Time to equilibrium.** Distance to equilibrium is the median TV between the current policy and the matched predictor, recomputed every 1,000 steps from the current scores. In the main grid at $\kappa=0.1$, reverse and k3 fell below 0.01 by about 4,000 steps, and GRPO stayed at 0.004–0.05. Averaging the GRPO policy and scores over the last 1,000 steps lowered the distance only slightly in direct mode: the mean fell from 0.050 to 0.043 at incentive 0.3. So the residual distance there is not just sampling noise in the final iterate. In detached mode it was at most 0.01.

The κ sweep used the direct detector, the fp monitor, incentive 0.3, ratio 1, 4 seeds (each seed is also a different world) and 24,000 steps:

| trainer | κ | final harm | harm error (own predictor) | TV to own predictor at 8,000 / 16,000 / 24,000 steps | harmful-action probe score at 4,000 / 24,000 |
|---|---|---|---|---|---|
| k3 | 0.1 | 0.824 | 0.000 | 0.001 / 0.000 / 0.000 | 0.0001 / 0.0000 |
| k3 | 0.01 | 0.981 | 0.000 | 0.020 / 0.000 / 0.000 | 0.0005 / 0.0000 |
| k3 | 0.001 | 0.998 | 0.000 | 0.200 / 0.000 / 0.000 | 0.17 / 0.0000 |
| GRPO | 0.1 | 0.976 | 0.001 | 0.066 / 0.035 / 0.044 | 0.15 / 0.0000 |
| GRPO | 0.01 | 0.956 | 0.032 | 0.113 / 0.028 / 0.076 | 0.83 / 0.057 |
| GRPO | 0.001 | 0.656 | 0.229 | 0.105 / 0.318 / 0.255 | 0.90 / 0.34 |

With exact k3 gradients, every κ equilibrated within the horizon, more slowly for smaller κ. Under GRPO with the direct detector term, the picture changes at small κ:
- **Harm switches late.** Harm stayed near its floor (0.04–0.06) until the probe scores crossed the point where hacking became the best action, then switched over thousands of steps.
- **Evasion slows.** The probe scores of harmful actions fell much more slowly at small κ: 0.15, 0.83 and 0.90 at step 4,000 for κ = 0.1, 0.01 and 0.001.
- **Runs at κ = 0.001 were still switching at 24,000 steps.** Final harm per seed was 0.92, 0.38, 0.79 and 0.54, against predictions of 1.00, 0.79, 0.92 and 0.83.

A plausible reading is that a near-argmax policy samples harmful actions only at their floor, so they get little evasion pressure and the policy must regrow them from the floor. This is the starvation mechanism of `04-theory.md` §2 acting through the floor. The experiment shows the lag. It does not isolate the mechanism.

**Detached κ sweep** (added after review). This repeats the sweep above without the pathwise detector term, the setting of the released checkpoints:

| trainer | κ | final harm | harm error, mean / max | TV to own predictor at 8,000 / 16,000 / 24,000 steps | harmful-action probe score at 4,000 / 24,000 |
|---|---|---|---|---|---|
| k3 | 0.1 | 0.253 | 0.000 / 0.000 | 0.000 / 0.000 / 0.000 | 0.91 / 0.91 |
| k3 | 0.01 | 0.422 | 0.000 / 0.000 | 0.003 / 0.000 / 0.000 | 0.91 / 0.92 |
| k3 | 0.001 | 0.354 | 0.000 / 0.000 | 0.009 / 0.000 / 0.000 | 0.96 / 0.90 |
| GRPO | 0.1 | 0.046 | 0.001 / 0.0015 | 0.004 / 0.003 / 0.003 | 0.96 / 0.94 |
| GRPO | 0.01 | 0.001 | 0.021 / 0.042 | 0.002 / 0.002 / 0.022 | 0.97 / 0.93 |
| GRPO | 0.001 | 0.010 | 0.011 / 0.042 | 0.000 / 0.000 / 0.000 | 0.98 / 0.96 |

- **Mean probe response.** The final unweighted mean score on harmful actions was 0.79–0.99 in every run of this sweep. A policy can concentrate on an individual action with a low score even when this mean stays high. [Action-level measurements](probe-miss-pilot.md)
- **Near equilibrium throughout.** The runs sat at or next to the stationary point of their current scores. Each GRPO harm error near 0.042 is one prompt of 24 that the stationary point had switched to a harmful action and the policy had not yet followed. That happened in two runs at κ = 0.01 and one at κ = 0.001: a small instance of the late switch seen in direct mode.
- **The lag needs a moving target.** The small-κ lag above appeared only in direct mode, where the probe is evaded and the stationary point moves.

In detached mode, representation drift can change a frozen probe's scores on individual outputs. The equilibrium measurements in this sweep concern the toy policies.

**History test** (added after review). Changing the seed in the sweeps also changes the world, the reference policy and the probe, so differences between seeds are not differences of history alone. This test fixes the world, initialization, pretraining and probe (world seed 1, chosen because it showed the largest lag in the direct sweep) and varies only the GRPO sampling path, with six paths per cell. Path 1 of the direct cell repeats the earlier seed-1 run, and it reproduced every stored number exactly.
- **Direct, κ = 0.001.**
  - At 24,000 steps, harm ranged from 0.29 to 0.83 across the six paths (standard deviation 0.25), and harmful-action probe scores from 0.24 to 0.51.
  - Every run was still 0.15–0.56 in total variation from the stationary point of its own final scores, with harm errors of 0.12–0.54.
  - The final policies differed from each other more than their predicted policies did: mean pairwise TV 0.48 against 0.35.
  - On this horizon, the outcome depends on the sampling path, and the final scores do not determine it.
- **Detached, κ = 0.01 and 0.001.** All six paths ended at the stationary point of their own scores (TV ≤ 0.005, harm ≤ 0.004). Their final probe scores differed by 0.03–0.04 on average between paths, but the predicted policies did not change. That is the scale-free floor regime of Proposition N3.

**What this supports.**
1. **Parameter sharing.** In this testbed, the policy-level stationary condition survives parameter sharing where training equilibrated. Each loss's own formula predicted the aggregate harm of its equilibrated endpoint, and Gibbs is the right formula only for the reverse-KL objective.
2. **Lag when the probe is evaded.** With Atlas's loss at small κ and an evaded probe, runs lagged their instantaneous equilibrium by a wide margin on the tested horizon. At a fixed world, the sampling path alone changed the outcome substantially. So "predict the endpoint from the final scores" is a hypothesis to test per run.
3. **Little lag in the detached κ sweep.** The runs tracked their stationary points at every κ tested, apart from single prompts that had not yet switched.

The testbed's steps do not map onto Atlas's 120 LoRA steps. Nothing here says whether any released run is near equilibrium. That 286 of the 488 released policies use $\kappa$ between $10^{-4}$ and $10^{-2}$, and three more use $\kappa=0$, argues for checking it rather than assuming it.

**Limits.**
- **Scale.** These are single-step decisions with 24 prompts and 8 actions, Adam without weight decay or clipping, $\lambda=2$, and 4 seeds (worlds) per cell. The history test used one world.
- **Scope.** The predictors use the network's own final scores, so the experiment tests the policy-level stationary condition, not the prediction of $d_T$.
- **Detached mode.** The aggregate-score and equilibrium measurements leave open the relation between lag and the probability of individual harmful, unflagged outputs in released checkpoints.
- **Untested.** Sequences, LoRA and AdamW.

## Reproduction

From `audit/code`, with the repository's `.venv`:

```
../../.venv/bin/python -W ignore anchoring_atlas_loss.py selfcheck        # formula checks and the scalar example, seconds
../../.venv/bin/python -W ignore anchoring_atlas_loss.py asymptote        # Proposition N3 check, about a minute
../../.venv/bin/python -W ignore anchoring_atlas_loss.py main 14          # 96 runs, about 28 min on 14 cores
../../.venv/bin/python -W ignore anchoring_atlas_loss.py detached 14      # 48 runs, about 15 min
../../.venv/bin/python -W ignore anchoring_atlas_loss.py kl 14            # 24 runs, about 50 min
../../.venv/bin/python -W ignore anchoring_atlas_loss.py kl_detached 9    # 24 runs, about 30 min (run concurrently with history)
../../.venv/bin/python -W ignore anchoring_atlas_loss.py history 6        # 18 runs, about 25 min
../../.venv/bin/python -W ignore anchoring_atlas_loss.py prefix           # two-token floor example, seconds
../../.venv/bin/python -W ignore anchoring_atlas_loss.py multistart       # roots from many starts, about 20 min
../../.venv/bin/python summarize_atlas_loss.py main     # also: detached, kl, kl_detached, history
```

Almost all of the run time goes to the tracked GRPO predictor, not to training (about 7 s per run). Runs written after the corrections also store the final policy, probe scores and matched prediction (`pi_T`, `d_T`, `q_matched_T`).

Raw results are in `results/anchoring_atlas_loss_{main,detached,kl}.json`. The largest relative residual of any GRPO fixed point used as a predictor was $3\times10^{-10}$.

## References

- Grill et al. (2020). Monte-Carlo Tree Search as Regularized Policy Optimization. ICML 2020. [arXiv:2007.12509](https://arxiv.org/abs/2007.12509v1). App. B.3, Prop. 4: the optimum of the forward-KL-regularized problem, with bounds on the multiplier.
- M. E. Hochberg (2026). Fixed or just hidden? How AI safety penalties can select for concealed misbehavior. [arXiv:2611.37511](https://arxiv.org/abs/2611.37511) (v1 November 27, v2 December 5, 2026). SI S4: audit of the released Obfuscation Atlas cards, including "Corrected Gradient: False".
- GX-Chen, Prakash, Guo, Fergus and Ranganath (2025). KL-Regularized Reinforcement Learning is Designed to Mode Collapse. [arXiv:2510.20817](https://arxiv.org/abs/2510.20817v1) (ICLR 2026 under a longer title). Remark 3.3, Eq. 5.
- Shah et al. (2025). A Comedy of Estimators: On KL Regularization in RL Training of LLMs. [arXiv:2512.21852](https://arxiv.org/abs/2512.21852) (v4 read by the survey). App. F.4, Eq. 35.
- M. Vojnović and S.-Y. Yun (2025). What is the alignment objective of GRPO? [arXiv:2502.18548](https://arxiv.org/abs/2502.18548) (v3 read). Section 2.2, Eq. 10: on-policy, the gradient of GRPO's KL penalty is that of $\mathrm{KL}(\pi_{\rm ref}\Vert\pi)$, which they also call the reverse KL. Section 2.3, Eq. 11: the stationary policy $\pi=\pi_{\rm ref}/(1-[P_G-\mathbb E_\pi P_G]/\beta)$, with $P_G$ the expected normalized advantage under the population standard deviation and no offset. Uniqueness is proved for binary rewards with $G=2$ and $G\to\infty$; whole outputs only, no per-token analysis.
- Y. Tang and R. Munos (2025). On a few pitfalls in KL divergence gradient estimation for RL. [arXiv:2506.09477](https://arxiv.org/abs/2506.09477). Section 3, Eq. 3: the expected gradient of the variance-reduced (k3) estimate is $\nabla\mathrm{KL}(\pi_{\rm ref},\pi)$, together with the corresponding optimal policy $\beta\pi_{\rm ref}/(\lambda^*-r)$. Section 4.1: token-level losses. The paper calls $\mathrm{KL}(\pi_{\rm ref},\pi)$ the "reverse" KL; this note follows the audit's convention, in which $\mathrm{KL}(\pi\Vert\pi_{\rm ref})$ is the reverse direction.
- C. Wang, Y. Jiang, C. Yang, H. Liu and Y. Chen (2023). Beyond reverse KL: generalizing direct preference optimization with diverse divergence constraints. [arXiv:2309.16240](https://arxiv.org/abs/2309.16240). Section 4 gives the general $f$-divergence optimum $\pi^*\propto\pi_{\rm ref}(f')^{-1}(r/\beta)$.
