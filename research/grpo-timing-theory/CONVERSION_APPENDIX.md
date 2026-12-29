# Appendix · Measuring what exposure changes

Companion to [the consolidated section](CONVERSION.md). All results below are [proof] unless marked otherwise.

## A. Exact reward contrasts and attribution

Fix the pre-draw history including the scheduled prompt. In (1), the sampled k3 coefficient for action l is κ(q_l/p_l−1) multiplying ∇log p_l. Taking counts into account and subtracting the score mean gives k_F,k_M. Rewards sum to zero after centering, including a zero-variance group by convention. Thus the two log-odds gradients span the group update. This requires a single categorical decision and detached rewards. Changing the temperature, action support, token aggregation, or differentiating a sampled importance factor changes the model unless absorbed into those gradients.

**Three notions of effect.** Denote by Φ(g) the resulting panel value, including the actual optimizer and forward. Let g^K=k_F a_i+k_M b_i, g^F=r_F a_i, g^M=r_M b_i. For every group, add the consecutive differences along
$$
 L(w)\to Φ(0)\to Φ(g^K)\to Φ(g^K+g^F)\to Φ(g^K+g^F+g^M).
$$
The last difference is the controlled reward effect in (2). The preceding terms are explicit carryover, KL on that history and flag reward given KL. Reversing the reward order changes the last two allocations by the interaction
$$
 Φ(g^K+g^F+g^M)-Φ(g^K+g^F)-Φ(g^K+g^M)+Φ(g^K).
$$
Retain or split this interaction explicitly. The total does not change.

A second intervention replaces every M with H, leaving existing F counts unchanged. For n'=(n_H+n_M,n_F,0) the effect equals the controlled difference plus Φ(g⁻(n))−Φ(g(n')). This second term includes the changed flag advantage, changed sampled KL weights and nonlinear interaction. The replacement may matter even in the all-M group, which has zero controlled reward contrast. Its event is n_M>0, whereas the reward-only event is 0<n_M<G.

A third quantity is E[ΔL|mixed M]−E[ΔL|no mixed M]. The law of total expectation makes total drift the no-mixed conditional mean plus π times this difference. Unlike the paired interventions, it compares naturally different group compositions. Calling it a local effect of the miss reward requires an additional assumption that the alternative group distribution agrees with the chosen counterfactual. These three quantities and the controlled reference probe answer different questions.

**Exact nonlinear gain.** In any group with r_M>0 the finite difference divided by r_M is well-defined even if the optimizer is nonsmooth. When Φ is differentiable and absolutely continuous along the segment, it equals
$$
 S_L(n)=\int_0^1 DΦ(g^-+t r_M b_i)[b_i] \,dt.
$$
Equation (3) follows because E[r_M S_L]=E[G⁻¹Σ 1_{draw=M} A_draw S_L], and every draw has the same expectation. In particular β(p) uses the distribution of seven other draws given a tagged M. It is not the unweighted conditional advantage on a mixed group. The contribution per group can be negative despite the positive reward contrast.

**Optimizer correction.** For a common base state let d(g)=η[P(g)(h+q_t g)−ωw] be a no-lookahead AdamW displacement using ascent gradients. Use bias-corrected historical numerator h, current coefficient q_t and reciprocal denominator P defined in [SHARED Appendix C](SHARED_APPENDIX.md). Compare g₁=g and g₀=g⁻. Put bars for the two-branch mean and Δ for difference. Then Δg=r_M b_i. For l=∇L and P_*=P(0),
$$
 I_L=η q_t W l^\top P_* b_i+
 E\left[η l^\top\left(q_t(\bar P-P_*)Δg+
 q_t ΔP\bar g+ΔP h\right)+R_n\right].
$$
Indeed expand Δ(Pg)=P̄Δg+ΔP ḡ, and integrate the readout derivative along the chord. For Hessian norm bounded by H on the convex hull of w and both endpoints,
$$
 |R_n|\le H\|d_1-d_0\|\max(\|d_1\|,\|d_0\|).
$$
Thus an explicit absolute bound on deviation from the first term is the sum of expected absolute adaptive projections and this upper bound. If the first term dominates that bound the sign is certified. The decomposition is conditional on the chosen baseline P_* and the same moments. The sign guarantee does not apply to unresolved numerical residuals. In a quantized forward, retain the exact finite difference and report any reconstruction discrepancy separately.

**Aggregation.** For equal-weight snapshots indexed by t, let D_t=Gm_t, u_t=β(p_t)/G, l_t=η_t q_t b_tᵀP_{*,t}b_t and c_t the full unprojected transfer in (5). The sum of fixed terms is ΣD_t u_t l_t c_t. For D_+=ΣD_t>0, put brackets for averages with weights D_t/D_+. The sum divided by D_+ is exactly
$$
 [u][l][c]+[u]\operatorname{Cov}(l,c)+\operatorname{Cov}(u,lc).
$$
Add the accumulated adaptive and readout terms separately. This identity follows by adding and subtracting [u][lc]. Zero local norms give zero direct contributions, so one may define c=0 on those states for this identity only. Do not use a zero imputation for scored ratios. For pooled R the denominator is the sum of projected residual norms, whereas for this decomposition the input weight is D_t u_t. None of these weighting systems generally coincide.

A useful two-arm bookkeeping identity uses effective per-draw strength S=I_L/D at the same scheduled time in each arm (where D>0). Then ΔI_L=mean(S) ΔD+mean(D) ΔS exactly with the arithmetic mean across arms. This splits an observed drift contrast into opportunity and response terms without asserting mediation. Each S reflects that arm's earlier trajectory. An intervention on exposure could change all future S values and baseline drifts.

**More than a direct score.** Let ℓ be a panel gradient. A raw reference shift on 7H/1F produces
$$
 Δg=\frac{.9κ f_0}{8}
 \left[\left(1/f-1+7f/h\right)a_i-m(1/f-7/h)b_i\right]
 =d_F a_i+d_M b_i.
$$
Here f₀ is initial competitor probability, and the equality follows by subtracting κ times the two reference shifts on their sampled scores. Because d_F>0, raw projected response divided by d_F equals ℓᵀa_i+(d_M/d_F)ℓᵀb_i. A small |d_M/d_F| does not bound the contamination without a bound on |ℓᵀb_i|. This observable cannot identify either local strength or miss transfer. Scaling the logits by temperature also scales the gradients, so the observed task comparison incorporates the production temperatures.

## B. Counterexamples with controlled initial probabilities

### B.1. Stronger exposure, slower learning, identical ratios

Take two otherwise identical single-prompt experiments with the same κ∈(0,.1], original reference, starting f=zρ,m=ρ and independent logits. A duplicate held-out prompt has identical scores and features. In one model scale every trainable logit feature by √d, 0<d≤1, leaving all initial intercepts unchanged. Equivalently the Gram matrix is d times the independent-logit Gram. For SGD the entire sampled process is exactly the original one with step dη. In the normalized clock θ=ρηn the limiting confirmation time becomes T/d by [ANCHOR §6](ANCHOR.md). The local and duplicate-panel gradients coincide, so R=1 and Q=1 whenever defined for any common optimizer. In particular these ratios cannot tell the models apart. The timing assertion here is for SGD.

For the unscaled limiting miss ratio M, at θ=0,
$$
 (\log M)'(0)=-Bzα_0+Cβ_0.
$$
This follows since the initial KL force vanishes and the initial U and j speeds are zα₀ and β₀. Choose z>Cβ₀/(Bα₀). Then M strictly decreases through some interval [0,θ₀]. At a common budget θ in that interval the limiting integrated exposures for d and 1 are
$$
 G\int_0^θ M(d\cdot u)\,du \quad\text{and}\quad G\int_0^θ M(u)\,du,
$$
respectively. The slower model has **strictly greater** early exposure for every fixed d<1. Take d arbitrarily small for arbitrarily large time ratios. The order of limits here takes rarity to zero at fixed d. Taking θ small makes the two exposures arbitrarily close in relative terms as well. At a later scaled budget strictly between T and T/d the unscaled incidence tends to one and the slower incidence to zero. R and Q remain normalized identities. This example holds with a positive competitor and the actual sampled k3 penalty.

### B.2. Equal exposure at every step and fixed initial probabilities

Take one training process from the preceding family, with its own panel initially a duplicate. Choose a *fixed* sufficiently small positive ρ,η and a finite budget N₀ so that the training confirmation probability by N₀ exceeds .9, possible by the convergence theorem. Fix these numbers thereafter. Keep the same training policy, sampling, optimizer and coupling. Change only a passive evaluation prompt to have x_eval=x_train and y_eval=y₀+δ(y_train−y₀), 0<δ≤1. This is an affine readout, initially identical for every δ. For any arbitrarily long finite N>N₀, the finite tree of histories through N has a finite maximum positive y displacement Y_N since all probabilities remain strictly positive at finite logits. Choose δ small enough that exp(y₀+δY_N)<.1. Then m_eval≤exp(y_eval)<.1 throughout that tree, while δ=1 confirmed by N₀ with probability above .9. This proves arbitrarily separated median confirmation times including the possibility of nonconfirmation. All training exposures, observed draws, group coefficients and training trajectories are **exactly the same** path by path, even if evaluated far beyond the early window. The construction concerns passive transfer, not two initial policies with unequal odds.

### B.3. Why total effective reinforcement still falls short

For any panel, actual movement depends on I+B and the sampling innovation, not I alone. Even the final sum of actual changes cannot fix the event. A panel can stay above .10 for the final 20 evaluations or cross only on the last evaluation with the same initial and final probabilities. Moreover mean y need not determine m. At x=0 on two prompts, y=(−4,−4) and (0,−8) have equal mean y yet mean miss probabilities below .01 and above .16 respectively. This is why a held-out mean-probability readout and positional checks are part of the measurement plan.

## C. A finite-budget certificate and its limits

Use L_t equal to the post-update panel mean m. The information available before group t includes its scheduled prompt. Define D_t by (2) and ξ_t=L_t−L_{t−1}−D_t. Conditioning first on that information makes ξ_t a martingale difference, also if the entire independent prompt schedule is revealed initially. Put Z_n=L₀+Σ_{t≤n}D_t. For a length-20 streak define the margin
$$
 S_N(v)=\max_{20\le n\le N}\min_{n-19\le j\le n}(v_j-.10).
$$
The event is S_N(L)≥0. The functional is 1-Lipschitz in uniform distance by the max and min inequalities. Both Z and its margin are generally random.

Let c_t be the conditional range width of possible L_t over the 45 groups given the state, or any predictable upper bound. For ε>0 and deterministic V>0,
$$
 \Pr\{\max_{n\le N}|L_n-Z_n|\ge ε,\ \sum_{t\le N}c_t^2\le V\}
 \le 2\exp(-2ε^2/V).
$$
To see this, the conditional log moment generating function of ξ_t has second derivative equal to the variance under exponential tilting. A variable in an interval of width c_t has variance at most c_t²/4 by comparison with its midpoint. Integrating twice from zero bounds the log moment generating function by u²c_t²/8. The exponential of the partial sum times u minus the accumulated bound is a nonnegative supermartingale. Stop on first crossing, using the accumulated range cap, and optimize u=4ε/V for each sign. Consequently with e=2 exp(−2ε²/V)+Pr(Σc_t²>V),
$$
 \Pr(S_N(Z)\ge ε)-e\le\Pr(τ\le N)\le\Pr(S_N(Z)\ge-ε)+e.
$$
For a fixed range budget known to hold surely the last probability in e vanishes. The cap must be fixed or its selection accounted for. A few checkpoint probes cannot certify it. With coarse bounds the interval can be vacuous. This is an explicit sufficient margin condition, not a calibrated GPU risk estimator.

For integer confirmation τ and cap N, define F(n)=Pr(τ≤n). Then
$$
 E[\min(τ,N)]=\sum_{n=0}^{N-1}(1-F(n)),\quad
 E[\min(τ_B,N)-\min(τ_A,N)]=\sum_{n=0}^{N-1}[F_A(n)-F_B(n)] .
$$
These follow from the tail-sum identity, including events at N, which count toward incidence but save zero capped updates. Joint censoring is a zero contribution to this contrast, not evidence of equal latent times. In the copy sample, 18 pairs were jointly censored and only two A runs could contribute savings. Even placing both at the earliest observed confirmation in any arm (1,040) would give just 2(2,400−1,040)/20=136 mean updates, below the frozen 200. This is retrospective arithmetic. The prespecified horizon itself allowed confirmation as early as update 20.

**Relation to the asymptotics.** When the assumptions of [ANCHOR](ANCHOR.md) or [SHARED](SHARED.md) imply T/t₀→1 in probability, incidence goes to zero or one for budgets separated from t₀ by a fixed relative margin. Two distinct constants imply ordered hitting times with probability tending to one in any coupling in the common scale. Both can establish with limiting probability one at long enough scaled horizons. At equality, sequences t₀(1±ε_n), ε_n↓0, have the same first-order limit and opposite behavior at budget t₀. Even arbitrary mixtures do. The first-order law alone cannot settle that regime. These statements do not identify eventual prevention, fixed-step AdamW ordering, an uncapped expectation, or censoring beyond observed follow-up.
