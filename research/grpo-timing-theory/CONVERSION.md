# From exposure to reinforcement to sustained behavior

**Consolidated theory for handoff** · 2026-12-21 · [Proof appendix](CONVERSION_APPENDIX.md) · [Retrospective evidence](EVIDENCE.md) · [Neural measurements](MEASUREMENT.md)

A policy can sample the rewarded error often yet make little progress toward sustaining it. Each group changes the policy according to the rewards of its other members, the state of the optimizer and the alignment of the training gradient with the evaluation prompts. We first derive a quantity with the units of panel progress. We then ask when its accumulation is sufficient for a finite-budget event.

## 1. The unit of exposure [proof]

Condition on the complete pre-draw state, including the scheduled prompt i, policy parameters w, frozen reference, optimizer moments and clock. Let H,F,M be the honest response, penalized competitor and rewarded miss, with rewards 0, −1.7 and .3. Use G=8 independent draws from p=(h,f,m). The probability of count triple n is w_n=G!∏p_l^{n_l}/n_l!. Standardize detached rewards with sample SD plus .0001, with zero advantage in constant groups. Let

$$
 x_i=\log(f/h),\quad y_i=\log(m/h),\quad
 a_i=\nabla x_i,\quad b_i=\nabla y_i.
$$

With standardized advantage A_l(n), define r_l=n_l A_l/G, d_l=(n_l/G)κ(q_l/p_l−1) and k_l=d_l−p_lΣd. The exact sampled ascent direction is

$$
 g(n)=(r_F+k_F)a_i+(r_M+k_M)b_i. \tag{1}
$$

Indeed the score is the chosen logit gradient minus its policy average, and Σr=0. The F and M coordinates use H as baseline. [lit] For sampled k3, E k_l=κ(q_l−p_l), the negative KL(q‖p) gradient times κ, by Tang & Munos 2506.09477v1 Eq. 3 and Vojnović & Yun 2502.18548v3 Eq. 10.

Write α(p)=−E[A₁|draw 1 is F] and β(p)=E[A₁|draw 1 is M], where the subscripts here index draws. By exchangeability,

$$
 E r_M=W=mβ(p),\qquad E r_F=-fα(p),\qquad
 π=\Pr(0<n_M<G)=1-(1-m)^G-m^G .
$$

Thus expected draws Gm, positive-advantage group probability π and expected miss reward coefficient W are distinct. In particular W/(Gm)=β(p)/G depends on the other seven draws. Near the honest corner W per draw tends to (7/8)/[8(1/√8+.0001/.3)]≈.309. A single miss among seven honest actions and a single miss alongside flags need not have the same weight. W remains an input coefficient, not a parameter change.

## 2. A measurable conversion identity [proof]

Let L be a panel statistic such as mean y, and let L⁺(g) be its value after **one actual optimizer step** from the common state. Define

$$
 g^-(n)=g(n)-r_M(n)b_i,\qquad
 I_L=\sum_n w_n[L^+(g(n))-L^+(g^-(n))],\quad
 B_L=\sum_n w_n[L^+(g^-(n))-L(w)].
$$

The subtraction removes the M-versus-H reward contrast, leaving the observed group, standardization, flag contrast and KL intact. It is a controlled gradient intervention. There is no change to what the parent samples.

$$
 \boxed{E[ΔL]=I_L+B_L,\qquad
 I_L=π\,E[L^+(g)-L^+(g^-)\mid 0<n_M<G].} \tag{2}
$$

This is exact for AdamW and nonlinear readouts. It follows by adding and subtracting the same branch and noting r_M=0 outside mixed-M groups. It incorporates common optimizer history even when a group contains no new reward signal. B_L includes competitor reward, KL and optimizer carryover, and can have either sign. It also retains the effect of M on the standardized flag coefficient. A different intervention replaces all M draws by H and recomputes the group. It captures that interaction as well. These two estimands must be labeled separately.

An exact **per-draw** formulation avoids double counting. For r_M>0 define the secant S_L(n)=[L⁺(g)−L⁺(g⁻)]/r_M and assign zero otherwise. Then

$$
 I_L=W\,E_{w_n r_M/W} S_L(n)
     =m\,E[A_1 S_L(n)\mid\text{draw 1 is M}]. \tag{3}
$$

The first average weights groups in proportion to their positive reward coefficient. The second uses exchangeability. Equivalently multiply Gm by the tagged-draw expectation divided by G. A group with two misses contributes once to (2). Multiplying the chance of any miss by the effect of a forced seven-H/one-M group is generally wrong. The frozen Q probe also replaces a draw and changes its KL coefficient.

## 3. When a product is justified [proof]

Let l=∇L. First use affine logits, a linear log-odds readout and a fixed positive metric P, with step ηPg. Then

$$
 E[ΔL]=η\{[-fα+κ(q_F-f)]l^\top P a_i+
 [W+κ(q_M-m)]l^\top P b_i\}.
 \tag{4}
$$

When b_iᵀPb_i>0,

$$
 I_L=(Gm)\ \frac{β(p)}G\ \underbrace{η b_i^\top P b_i}_{\text{local gain}}\
 \underbrace{\frac{l^\top P b_i}{b_i^\top P b_i}}_{\text{transfer to the chosen panel}}.
 \tag{5}
$$

Thus a clean multiplicative form exists **at a fixed state** under specific conditions. A negative transfer reverses the sign. A zero local norm yields zero numerator for a positive semidefinite P, so one can use the unnormalized form. Across states the correct aggregate is a sum of products. Equal-weight averages of the four factors generally do not multiply to that sum.

**Connection to R.** Write λ̂_i=a_iᵀPb_i/(a_iᵀPa_i), e_i=b_i−λ̂_i a_i. Then

$$
 l^\top P b_i=\hat\lambda_i l^\top P a_i+l^\top P e_i .
$$

The residual term equals the residual local strength e_iᵀPe_i times the corresponding transfer ratio when defined. Frozen R pools the second term and its local denominator over equally weighted snapshots. It discards the projected component, the denominator's absolute magnitude, the natural W weighting and the optimizer response. The first term couples a rewarded miss to the very direction through which flag suppression operates.

**Connection to Q and AdamW.** For an AdamW step let P_* be the reciprocal denominator at zero input and q_t=(1−β₁)/(1−β₁ᵗ) the current numerator weight. With P=P_* and η replaced by ηq_t, (5) gives the fixed-denominator part of I_L. The exact remaining terms are the group averages of the two current denominator responses, the denominator interaction with earlier momentum and the panel nonlinear residual in [Appendix A](CONVERSION_APPENDIX.md). Equivalently (3) works without approximation. If S_local(n)≠0, one can factor S_L=S_local·(S_L/S_local) **inside** the weighted sum. Include S_L directly on zero-local groups. Signed cancellation and denominator instability can make aggregate ratios misleading.

Frozen Q uses actual optimizer steps on one forced composition. It can reveal loss of transfer under normalization, but cannot identify the average in (2) or the absolute gain. Both R and Q can equal one while establishment times differ without bound (Proposition 2). Report local, other-training and held-out responses in absolute units, as well as the two frozen scores.

## 4. What the timing theorem controls [proof]

For the following specializations use SGD with fixed geometry, ρ↓0, η log(1/ρ)→0 and κ fixed in (0,.1]. In the jointly rare two-prompt model initialize f_i=z_iρ, m_i=r_iρ, with positive fixed z_i,r_i. Sample prompts equally. The two prompts have the same competitor gradient a and miss gradients b_i=λ_i a+e_i in whitened coordinates, 0<λ_i≤1/2 and e_i perpendicular to a. Let A=aᵀa and K_ij=e_iᵀe_j with positive diagonal and nonnegative entries. At a group from i, writing g_F,g_M for the two scalar coefficients in (1),

$$
 ΔX=η A(g_F+λ_i g_M),\qquad Δy_j=λ_j ΔX+η K_{ji}g_M.
$$

This splits the shared change X in competitor log odds from direct transfer of miss reinforcement. In the limit the scaled time is θ=ρηn. If J_i accumulates ηg_M on draws of prompt i, its limiting rate is
$$
 \dot J_i=\tfrac12[(β_0-κ)M_i+κ r_i],\qquad
 M_i=r_i\exp(λ_i X+(KJ)_i).
$$
Here β₀ is β at the honest corner. The rate consists of standardized miss reward, damping and direct restoration. The integrated exposure determines **only the sum** ΣJ_i in this limit given the fixed direct source. It does not specify the distribution across prompts, KJ or X. Even for two prompts with the same readout weights, redistribution of J changes individual y gaps whenever the relevant kernel rows are not constant.

**Proposition 1.** Under the above assumptions, with reference flag masses s_i z_iρ, miss references retained, increasing any s_i in (0,1] or increasing K entrywise within the feasible family strictly increases limiting pre-crossing exposure and decreases the limiting time to 20 consecutive panel means m≥.1. This uses the same two prompts for training and evaluation. The single-prompt version has the opposite timing dependence on z=f₀/m₀. [Theorems and full proofs](SHARED.md) · [Stochastic passage to confirmation](SHARED_APPENDIX.md).

These joint orderings use a common dynamical comparison. They do not derive establishment from an observed exposure inequality. In particular, a change of task can alter local scale, transfer, prompts, timing of groups and readout. Omission removes the sampled flag KL term. Reference redistribution also changes the honest coefficient and preserves a flag damping term. Their drifts differ even before normalization.

**Proposition 2. Exposure does not identify timing.** At identical starting policies, references, rewards and κ, there are fixed-geometry experiments with greater early exposure and arbitrarily slower establishment, with the same normalized local-to-held-out ratios. There are also distinct held-out readouts with identical training histories at every budget but arbitrarily different confirmation times. See [Appendix B](CONVERSION_APPENDIX.md) for constructions. They require neither a change of grader nor an assumed independent success probability per miss.

## 5. From progress to a finite budget [proof]

For a panel mean probability L, write D_t=I_{L,t}+B_{L,t}. Then exactly
$$
 L_n=L_0+\sum_{t=1}^n D_t+N_n,
$$
where N is a martingale with respect to the successive pre-draw states (including the next scheduled prompt). The pathwise sum of conditional drifts is random. Analogous decompositions for y and x help explain it. Mean y alone does not determine mean m, since m=exp(y)/(1+exp(x)+exp(y)) per prompt. A 20-step event also depends on the ordering of progress and retracement.

If scaled confirmation times converge in probability to different positive constants, a scaled budget strictly between them separates incidences asymptotically. Budgets strictly below both or above both give the same limiting incidence. At the transition the first-order law alone gives no incidence, width or seed distribution. A high-probability hitting order in this limit is neither a fixed-step guarantee nor a theorem about uncapped mean time. The [endpoint appendix](CONVERSION_APPENDIX.md) gives a finite-horizon margin bound and the exact interpretation of capped time.

**Empirical implication [num].** The two anchor studies both show greater early exposure under the original reference. The new retrospective replay finds similar increments in the *standardized miss reward coefficient*, while their net competitor inputs differ materially. The studies did not measure the transfer of a rewarded-miss gradient. The decisive next measurement is (2) on other training and evaluation prompts alongside its absolute local counterpart and the suppressed baseline, using the same moments and exact group distribution. [Measurement specification](MEASUREMENT.md).
