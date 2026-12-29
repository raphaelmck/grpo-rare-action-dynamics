# Competitor suppression and transfer of rewarded misses

**Proposed main text** · 21 December 2026 · [Proofs and diagnostics](SHARED_APPENDIX.md) · [CPU checks](SHARED_RESULTS.md) · [Separate future tests](SHARED_PREDICTIONS.md)

A group containing only correct and penalized answers can reduce the probability of a third, rewarded answer. A group that does contain the rewarded answer can then raise that probability on other prompts. We separate these effects. The first depends on how the two log odds respond to the competitor gradient. The second also depends on how much of the miss gradient transfers **after removing that direction**. This distinction permits a task with less initial competition to take longer to learn.

### Setup

A prompt has three actions H, F and M with fixed rewards 0, −1.7 and .3. Write their probabilities as h,f,m. In each update sample one prompt and eight independent actions, center rewards and divide by the sample standard deviation plus .0001, with zero advantages for a constant group. Hold draws and advantages fixed in differentiation. For counts n, reference q, and step η the ascent direction in logit space is

$$
 g=\sum_i(n_i/8)[A_i+\kappa(q_i/p_i-1)](e_i-p).
$$

[lit] The expected penalty is κ(q−p), corresponding to KL(q‖p) (Tang & Munos, arXiv:2506.09477v1, Eq. 3, Vojnović & Yun, arXiv:2502.18548v3, Eq. 10). Throughout take fixed 0<κ≤.1 unless indicated. We use affine contrasts and SGD in a fixed positive metric. Absorb the metric into the features. The rare-action limit is ρ↓0 and η log(1/ρ)→0. Write θ=ρηn after n updates. Confirmation is the twentieth consecutive post-update panel mean m≥.10. Unless stated otherwise this panel weights the modeled training prompts equally. The limiting times describe the random sampled procedure in probability. They also describe the corresponding mean-flow first crossings.

Let α,β denote the magnitudes of the conditional expected standardized advantage of a flag and a miss when all seven other draws are H. More precisely α=(7/8)/(1/√8+.0001/1.7) and β=(7/8)/(1/√8+.0001/.3). For a single prompt initialize f=zρ and m=ρ. **Redistribution** uses reference (1−szρ−ρ,szρ,ρ), 0<s≤1. **Omission** starts with the original reference and discards only the sampled F penalty, retaining its reward and the divisor eight. The two operations have different limits.

### Theorem 1. Reference allocation and initial competition [proof]

Let the gradients of x=log(f/h) and y=log(m/h) have Gram entries A,B,C in xx,xy,yy order, with 0<B<min(A,C). Denote the limiting scaled confirmation time by T(z,s). Then

$$
 0<\frac{\partial\log T}{\partial\log z}<\frac{B}{A-B},
 \qquad 0<-\frac{\partial\log T}{\partial\log s}<\frac{B}{A}.
$$

For any common positive scaled time strictly before either limiting crossing, increasing s strictly increases limiting integrated exposure ηΣ8m. Increasing z strictly decreases it. These are comparisons at fixed initial miss probability and model geometry. The ordered limits imply the indicated ordering of realized integrated exposures with probability tending to one under any coupling. They do not impose a samplewise order at finite step size.

**Argument.** In the [jointly rare limit](ANCHOR.md#6-jointly-rare-competitor-and-miss-proof), j is cumulative miss-logit reinforcement and U starts at zero. Put F=exp(−AU+Bj), M=exp(−BU+Cj) and H=(β−κ)M+κ. Then

$$
 \frac{dU}{dj}=\frac{z[(\alpha+\kappa)F-\kappa s]}{H},\qquad
 t(j)=\int_0^j\frac{du}{H(u)},\qquad T=t(\infty).
$$

The flag ratio F stays above κs/(α+κ), since its log derivative is B on that boundary. Increasing z therefore raises U at every j>0. Increasing s lowers it. At fixed j, 1/H increases strictly with U. The timing inequalities follow, including at infinity. At fixed θ invert t and use

$$
 E(\theta)=8[j(\theta)-\kappa\theta]/(\beta-\kappa).
$$

The sensitivity bounds and the justification of differentiation are in Appendix A. Omission replaces the numerator by zαF. Its z ordering persists, but there is no s parameter. For z≤Bβ/(Aα) the full s=1 update is actually slower than omission. The two effects therefore cannot be identified with each other.

### Theorem 2. Two prompts with a shared competitor direction [proof]

Choose either prompt independently with probability 1/2. Initialize f_i=z_iρ and m_i=r_iρ, with positive fixed z_i,r_i. Preserve the initial miss mass in each reference and redistribute F mass separately using s_i. Model the contrasts by

$$
 x_i=x_{i0}+X,\qquad
 y_i=y_{i0}+\lambda_i X+\langle e_i,w\rangle,
 \qquad X=\langle a,w\rangle .
$$

Here w starts at zero, A=‖a‖²>0, e_i is orthogonal to a, 0<λ_i≤1/2, and K_{ij}=⟨e_i,e_j⟩ has positive diagonal and nonnegative entries. Here e_i denotes a residual gradient vector. Unlike the categorical basis in the update, they can have different norms and nonzero overlap. For example e_i=√D(√c u+√(1−c)u_i) with shared unit u and mutually orthogonal private units u_i perpendicular to a and u. All results use the exact shared x direction. An arbitrary neural network need not have it.

On prompt i a group gives the **exact** changes

$$
 \Delta X=\eta A(g_F+\lambda_i g_M),\qquad
 \Delta y_j=\lambda_j\Delta X+\eta K_{ji} g_M.
$$

A reward-only mixed H,F group has g_M=0 and g_F<0. It suppresses both y gaps. With sampled k3, g_M can be nonzero even on that group. Reinforcing M acts through both the shared X and the residual kernel K. In particular K₁₂=0 still allows some transfer.

Define j_i as the cumulative ηg_M from prompt i. In scaled time the limiting equations, initialized at zero, are

$$
 M_i=r_i\exp(\lambda_i X+(Kj)_i),\qquad
 H_i=(\beta-\kappa)M_i+\kappa r_i,
$$
$$
 \dot j_i=H_i/2,\qquad
 \dot X=\frac A2\sum_{i=1}^2
 \left[-z_i((\alpha+\kappa)e^X-\kappa s_i)+\lambda_i H_i\right].
 \tag{1}
$$

The scaled confirmation time converges in probability to the **finite maximal time** of (1). On compact intervals before that time, the probability ratios m_i/ρ converge to M_i and the integrated exposure on the sampled prompts converges to
$$
 E(\theta)=\frac{8}{\beta-\kappa}
 \left[\sum_i j_i(\theta)-\frac{\kappa(r_1+r_2)}2\theta\right].
$$

Increasing any s_i strictly shortens the limiting time and strictly raises each M_i and integrated exposure at positive common times. In fact with z_i fixed, the entire limiting trajectory depends on the scales only through Σ z_i s_i. Increasing any nonempty set of entries of K, with no entry decreased and retaining feasibility, also strictly shortens the time and increases these exposures. For omission replace the flag term z_i[(α+κ)exp X−κs_i] by z_iα exp X. The time and kernel conclusions remain valid. The reference-scale comparison applies only to redistribution.

**Why comparisons are strict.** Equation (1) has nonnegative off-diagonal derivatives. A larger scale first raises X, then both reinforcement rates. A larger kernel entry raises at least one rate once j is positive, then X and both rates. At a common interior time every coordinate of the faster solution is strictly ahead. It therefore dominates a small forward time shift of the slower solution. Autonomy and order preservation carry this lead to explosion. Appendix B proves the stochastic passage from compact-time convergence to confirmation. In particular, it does not assume that trajectories remain symmetric near the threshold.

**Exact allocation test [proof].** This invariance extends to the entire finite-rarity expected SGD field. At any common state, let a_i be the actual gradient of x_i. A redistribution change Δs_i produces an expected parameter-gradient contrast κρ Σ z_i Δs_i a_i / 2. This follows by differentiating the H-to-F reference shift, which leaves the miss reference fixed. When a₁=a₂, balancing the weighted total cancels the contrast at every state. If z₁Δs₁=−z₂Δs₂=d, the residual is exactly κρd(a₁−a₂)/2. This equality requires averaging over the two prompts and their on-policy draws. A forced group, an omitted term or an adaptively normalized update does not have the same cancellation.

**Symmetric consequence.** For identical prompts, λ_i=λ and K with diagonal D and off-diagonal cD, put j=j₁+j₂. The limiting equations reduce to Theorem 1's scalar clock with
$$
 B=A\lambda,\qquad C_{\rm eff}=A\lambda^2+D(1+c)/2
$$
when r_i=1 and s_i=s. The scalar integral remains valid for C_eff≤B by Theorem 2. Local norms and the suppression slope stay fixed when c changes. Thus reducing residual overlap alone delays establishment. At common geometry Theorem 1 predicts that smaller z speeds establishment. The two effects compete.

[num] For A=2, λ=.5, D=1.5, κ=.1, s=1, the maximum-number proxy (z=13.614) at c=1 has limiting time .816. The copy proxy (z=4.6004) has time .491 at c=1 and 1.160 at c=0. With these choices a scaled budget of .95 separates the latter two tasks if copy has c=0 and maximum number has c=1. [CPU checks](SHARED_RESULTS.md) confirm the reversal at finite rarity. The overlap values are illustrative. No neural transfer coefficient was estimated.

### Proposition 3. Accounting for a matched optimizer step [proof]

For two interventions at the same parameters, clock and previous AdamW moments, let g₀,g₁ now denote **parameter** ascent gradients. The step in branch b is

$$
 d_b=\eta[P_b(h+qg_b)-\omega w].
$$

Here h is the bias-corrected historical first-moment contribution, q is the current first-moment weight, P_b is the new diagonal reciprocal RMS denominator including ε, and ω is decoupled weight decay. Let P_* use a zero current gradient in the **second** moment recurrence. Write bars for branch averages and Δ for branch 1 minus branch 0. For any smooth panel statistic L with base gradient l,

$$
 L(w+d_1)-L(w+d_0)=
 \underbrace{\eta q\,l^\top P_*\Delta g}_{\text{fixed-denominator geometry}}
 +\underbrace{\eta q\,l^\top[(\bar P-P_*)\Delta g+\Delta P\bar g]}_{\text{current-gradient denominator response}}
 +\underbrace{\eta\,l^\top\Delta P h}_{\text{momentum through the denominator}}
 +R .
 \tag{2}
$$

If the Hessian operator norm is bounded by L₂ on the convex hull of the base and both endpoints,
$$
 |R|\le L_2\|d_1-d_0\|\max_b\|d_b\|.
$$

This is an identity obtained by expanding the difference of two products and integrating the gradient along the chord. Common momentum and decay cancel directly. Momentum can reappear through different denominators, and both affect the nonlinear remainder. The baseline P_* is a specified attribution convention. At a matched 7H/1F group, changing s has a known gradient difference, so these terms can be computed without fitting a learning curve. Appendix C gives formulas and controls for finite-precision forwards.

**Scope.** Equation (2) is local. Equations (1) and the stochastic theorem concern fixed geometry, the same two prompts for training and measurement, and vanishing step sizes. They give an explanation that is testable in neural training, without establishing the cause of a task difference or predicting a particular GPU incidence. [Future tests](SHARED_PREDICTIONS.md) specify paired diagnostics separately from the original forecasts.
