# Proofs, boundary cases and measurement details

Companion to [the proposed theory section](SHARED.md). The constants α,β in this appendix are the lone-outlier magnitudes. We use α(p),β(p) for the exact finite-group conditional magnitudes.

## A. Scalar derivatives and exposure [proof]

Use a=α+κ and L=κs for redistribution. For omission use a=α,L=0. Define the scalar right hand side and its derivative in the state variable by
$$
 G=z(aF-L)/H,\quad Q=(H-\kappa)/H,\qquad
 G_U=-Az a F/H+B Q G.
$$
Starting at F=1, the equation (log F)'=B−AG implies F>L/a for every finite j. Thus U increases and
$$
 -G_U=(A-BQ)G+AzL/H>0.
$$
A uniform lower bound on F for z in a compact positive interval follows also at L=0. At F sufficiently small the log derivative is at least B−Az a F/κ>B/2. Therefore M=F^{B/A}exp[(C−B²/A)j] grows at least exponentially up to a constant factor. The solution exists for all j by the resulting upper bound on U and positivity of H. In particular 1/H has an integrable exponential majorant. These facts need D=C−B²/A>0, even when C≤B.

For p=z,s the variational equation and its solution are
$$
 W_p'=G_U W_p+G_p,\quad W_p(0)=0,\qquad
 W_p(j)=\int_0^j \exp\left(\int_u^j G_U(v)\,dv\right) G_p(u)\,du .
$$
Here W_p is ∂U/∂p, and the partials at fixed U are G_z=G/z and G_s=−zκ/H (redistribution only). Hence W_z>0 and W_s<0 for j>0. The nonnegative inputs to zW_z and −sW_s are G and zL/H. From the expression for −G_U, constant strict upper barriers are 1/(A−B) and 1/A respectively. The formula
$$
 T_p=\int_0^\infty \frac{BQ}{H} W_p\,dj
$$
follows by dominated differentiation, using these bounds locally uniformly at z,s>0 (one-sided at s=1). This proves both elasticity bounds, with the z bound also valid for omission. For instance changing z by a factor u>1 increases the limiting time by a factor strictly between 1 and u^{B/(A−B)}. Increasing s by that factor within its domain gives a time ratio strictly between u^{−B/A} and 1.

The truncated derivative t_p has the same sign. At fixed θ before either crossing, the derivative of the limiting integrated exposure is
$$
 E_p(\theta)=-8 H(j)\,t_p(j)/(\beta-\kappa),\qquad j=t^{-1}(\theta).
$$
The direct source κ is independent of z and s. This identity concerns the exposure integral. It does not require instantaneous M to be monotone in time. Convergence of the integral, also in mean on strict pre-crossing compact intervals, follows by the compact argument in B.2 with one prompt or directly from the scalar compact convergence of [ANCHOR §6](ANCHOR.md) and its bounded sampled increments.

**Extreme ratios.** As z↓0 both clocks approach log(1+κ/(β−κ))/(Cκ). At z=0 the one-sided derivative is obtained with H₀=(β−κ)exp(Cj)+κ and
$$
 W_z(j)=\int_0^j (a e^{Bu}-L)/H_0(u)\,du.
$$
For justification U≥0 gives F/H≤exp(−(A−B)U−(C−B)j)/(β−κ). When C>B this bounds W_z independently of z, enough for the derivative at zero. The value limit itself only needs D>0 by the lower F barrier. For fixed positive s and z→∞, F tends to κs/(α+κ) for each j>0. Indeed on any finite j interval F≤exp(Bj), H≤H₀ and
$$
 (F-L/a)'=BF-AzaF(F-L/a)/H .
$$
Use F≥L/a to bound the forcing by a constant and the contraction below by a positive multiple of z. Integrating 1/H then gives
$$
 T(\infty,s)=\frac{1}{D\kappa}\log\left(1+\frac{\kappa}{(\beta-\kappa)[\kappa s/(\alpha+\kappa)]^{B/A}}\right).
$$
This saturation is specific to a positive flag source. For omission, (1/F)'=−B/F+Azα/H implies 1/F grows at least linearly in z at each fixed j>0 by H≤H₀. Thus H tends to κ pointwise, so the omission time diverges by integrating first on arbitrarily long finite intervals. At small z the sign can be reversed. For z≤Bβ/(Aα), at F=1 both full (s=1) and omission have log derivative B−Azα/[(β−κ)exp(Dj)+κ]≥0, strictly positive for j>0. Both stay above one there by comparison. At the same U the full numerator then exceeds omission by zκ(F−1)>0. Full takes longer. At least one sign change as z varies follows from continuity. We do not infer uniqueness of that reversal.

## B. Stochastic two-prompt proof [proof]

### B.1. Finite-group identities

Let the history be taken before selecting a prompt. Within prompt i conditioned on the action of one draw, the expectation over seven others is a polynomial in probabilities. The centered reward gradient has component n_l A_l/8. Hence for the exact conditional drift of −g_F and g_M at prompt i, respectively,
$$
 u_i=f_i(\alpha(p_i)+\kappa)-\kappa s_i z_i\rho,\qquad
 v_i=m_i(\beta(p_i)-\kappa)+\kappa r_i\rho .
$$
For omission the pair is
$$
 u_i=f_i[\alpha(p_i)-\kappa(z_i\rho-f_i)],\qquad
 v_i=m_i[\beta(p_i)-\kappa(1-z_i\rho+f_i)]+\kappa r_i\rho .
$$
For the latter, subtract κ(z_iρ−f_i)(e_F−p_i) from the full expectation at s=1, with e_F the categorical basis vector. This operation acts on the per-sample gradient before the optimizer. It is not redistribution with s=0.

Let j_i increase by ηg_M only when i is drawn. All identities below use logits on the original sampling scale. Exactly,
$$
 f_i/h_i=(z_i\rho/h_{i0})e^X,\qquad
 m_i/h_i=(r_i\rho/h_{i0})\exp(\lambda_i X+(Kj)_i).
$$
Consequently on every fixed compact in (X,j), f_i/ρ and m_i/ρ converge uniformly to z_i exp X and M_i. The conditional increments divided by ηρ converge uniformly to (1). All sampled κq_l/p_l are bounded on the compact. Per update the conditional expected absolute increments are O(ηρ), since a non-H draw has probability O(ρ) and an all-H group has a score in the F,M coordinates of order ρ. Increments are bounded by O(η) so conditional second moments are O(η²ρ).

### B.2. Compact times and exposure

Up to exit from a fixed compact neighborhood of the ODE on [0,t₀] before its maximal time, the accumulated variance of the centered increments is O(η). The martingale maximal inequality and the integral Lipschitz bound give uniform convergence in probability of the linearly interpolated process, hence exit probability tending to zero. Explicitly the supremum error is bounded by exp(Lt₀) times the sum of initial error, maximal centered sum, integrated uniform drift error, and the ODE mesh error, with L the compact Lipschitz constant. One may add a coordinate for ηΣ8m on the successive selected prompts. Its drift on the scaled clock converges to 4Σ M_i and its variance is no larger in order. Integrating (1) proves the exposure formula. No threshold is reached on that compact with high probability.

For the mean statement, fix a small positive error tolerance. A centered scalar increment Y has |Y|≤cη and conditional variance ≤cη²ρ. For 0<u≤1 Taylor expansion gives conditional E exp(±uY/η)≤exp(c' u²ρ). Multiplying these bounds with compensation and stopping at the first excursion bounds the maximal centered-sum tail at any fixed positive level d by 2 exp[(−ud+c'u²(t₀+1))/η]. Choose u small depending on d. A finite union over coordinates gives an exponential bound for the above compact exit and for fixed-size exposure deviations. The unstopped exposure is at most 8(t₀+1)/ρ. Thus η log(1/ρ)→0 implies convergence in L¹, and strict pre-crossing limits also order **unconditional expected** cumulative draws. For actual counts, expectation follows by conditioning each draw group. Integrated realized counts also converge in probability by the same compact variance estimate. A single prompt with fixed A,B,C has the same compact bounds. This argument gives no uniform integrability of uncapped hitting times.

### B.3. Deterministic continuation and ordering

In (1) each j_i increases. X is bounded from below because for large negative X a negative term of order exp X is dominated by a positive term of order exp(λ_i X). As long as j stays bounded, X is bounded from above since λ_i<1 and the negative term of order exp X dominates there. Since K is nonnegative with K_ii>0, j_i'≥c exp(K_ii j_i) for some c>0. The maximal time is finite and at least one j_i diverges there. At no finite point before that time does the limit hit a probability threshold. The scaled variables describe the rare region.

The field is cooperative in (X,j₁,j₂): every off-diagonal partial is nonnegative, with positive arrows X→j_i and j_i→X. This sign also holds for omission. For completeness, on a common compact time interval the solution difference for two ordered fields solves a linear equation with matrix the integral of the larger field's Jacobian on the segment between solutions and input the field difference along the smaller solution. Adding a large scalar multiple of the identity makes the matrix entrywise nonnegative, and the integrating factor with successive integration proves componentwise comparison. The positive arrows propagate any strictly positive input on an interval to all components at every later positive time. A larger s_i adds a positive constant in X. Increasing K entrywise adds a strictly positive rate in at least one row for θ>0 since all j_i>0. Thus M_i is strictly larger for each i at common positive times. The forward-shift argument in the main text is applied after both solutions have strictly separated, yielding a strict lifetime inequality since at least one smaller-solution coordinate diverges. Entrywise order cannot be replaced by positive-semidefinite order. For example replacing D times the all-ones matrix by that matrix plus ε times the two-node Laplacian leaves symmetric dynamics unchanged.

### B.4. From the rare region to confirmation

A separate tail argument is needed because compact convergence stops before explosion. Use either first threshold .10 or .11 for the uniform mean. Until the latter, m_i≤.22. Stop also if any j_i<−1, if max_i x_i>0 or if X<−L for a sufficiently large fixed L. In this region h_i≥.39, f_i is comparable to ρ exp X and m_i≥cρ exp(K_ii j_i) by nonnegativity of K. Consequently all sampled restoration coefficients are bounded. These bounds include the increment causing an exit.

Let M₀=7/√8. Centering and the maximum sample SD at reward range 2 give
$$
 \alpha(p)\ge \frac{1.7(7/8)(1-f)}{\sqrt{8/7}+.0001},\quad
 \beta(p)\ge \frac{.3(7/8)(1-m)}{\sqrt{8/7}+.0001},\qquad
 \alpha(p),\beta(p)\le M_0 .
$$
In particular v_i≥c(m_i+ρ) for either estimator mask. The conditional drift of j_i is ηv_i/2. Its conditional second moment is ≤Cη²(m_i+ρ), using the bounded increment and the expected absolute direct M weight plus score subtraction. For X the analogous second moment bound is Cη²Σ_i(f_i+m_i+ρ). Constants here may depend on all fixed task parameters.

Near the upper boundary max_i x_i∈[−.05,0], at least one f_i is between .38 and .5. Its f_i α(p_i) exceeds .32 and the other u is ≥−O(ρ). For omission the first u is at least f_i α(p_i)−O(ρ). Meanwhile Σ λ_i v_i≤.5·.22 M₀+O(ρ)<.273+O(ρ). Thus the X drift points strictly inward with order η. In the lower strip [−L,−L+1], the negative part is at most Cηρ exp(−L) while the positive part is at least cηΣ_i(m_i+ρ). Choose L large. The j_i lower strips also point inward.

For each such strip, orient the tested scalar coordinate toward the interior. If its conditional drift is at least cηw, its second moment at most Cη²w and its increments bounded by Cη, Taylor expansion makes exp(−u coordinate/η) a supermartingale on the strip for small fixed u>0. Stopping at exit bounds the probability of crossing a strip of fixed width from its inner edge in one excursion by C exp(−c'/η), accounting for O(η) entry overshoot. A union over entries up to O(1/(ηρ)) updates costs o(1). Thus these extra exits are negligible on any bounded scaled horizon.

Take Z_i=exp(−K_ii j_i). Taylor expansion on the live region gives
$$
 E[\Delta Z_i\mid\text{past}]\le-c\eta Z_i(m_i+\rho)\le-c'\eta\rho .
$$
Starting from j_i≥J the probability that no stop occurs for another ε in scaled time is at most C exp(−K_ii J)/ε by summing to the stop and using Z_i≥0. Choose a deterministic time before explosion when some limiting j_i exceeds J+1. Compact convergence gets the sampled process there with j_i≥J and no threshold with high probability. Send J to infinity then use the negligible exit bounds. Combined with B.2 this squeezes each first-hit time to the same limit. After the .11 hit, the pre-hit bounds on κq/p persist up to a factor of two for the next 19 steps by induction on the bounded logit changes. The uniform mean stays above .10 for small enough η. This proves the confirmation claim.

The .11 auxiliary threshold, two equally weighted training prompts and λ_i≤.5 give the numerical margins of this proof. No assertion about an arbitrary number of unsynchronized prompts follows from duplicating this estimate.

## C. Matched optimizer attribution [proof]

For ascent sign convention, prior first and second moments m₋,v₋, common AdamW clock t, and coordinatewise operations, write
$$
 h=\frac{\beta_1 m_-}{1-\beta_1^t},\qquad
 q=\frac{1-\beta_1}{1-\beta_1^t},\qquad
 P(g)=\operatorname{diag}\left(\sqrt{\frac{\beta_2 v_-+(1-\beta_2)g^2}{1-\beta_2^t}}+\epsilon\right)^{-1}.
$$
Use P_b=P(g_b), P_*=P(0). Negate stored first moments if a loss-descent implementation is used. [lit] Balles & Hennig, ICML 2018 §1.1 Eqs. 8–9, analyze the Adam moment ratio. [proof] For matched branches Δ[P(h+qg)]=ΔP h+q(average P)Δg+qΔP(average g). Add and subtract qP_*Δg to obtain (2). For the exact remainder let d(u)=d₀+u(d₁−d₀). Then
$$
 R=\int_0^1[\nabla L(w+d(u))-l]^\top(d_1-d_0)\,du .
$$
Integrate ∇L along the segment from w to w+d(u) and bound the norm of d(u) by max‖d_b‖. This proves the bound. It also shows why two large, almost equal momentum steps should not be assigned two independent quadratic error bounds.

**Geometry.** For each train prompt i let a_i,b_i denote its x and y gradients. Write the preconditioned projection coefficient and residual as
$$
 \hat\lambda_i=\frac{a_i^\top P_* b_i}{a_i^\top P_* a_i},\qquad
 e_i=b_i-\hat\lambda_i a_i .
$$
In the shared-X model, b_jᵀP_*e_i is exactly K_ji in that fixed metric. For general features it contains leakage from a_jᵀP_*e_i. Report e_jᵀP_*e_i as well, plus a_jᵀP_*e_i, to detect it. For L the evaluation mean y, the geometry term equals ηq times
$$
 (l^\top P_*a_i)\Delta g_F+(l^\top P_*b_i)\Delta g_M
$$
where the two g components on this line are logit gradients. The second term includes its projection onto a_i. Measuring only a no-miss probe cannot identify the residual transfer.

For fixed (7H,1F,0M), write Δs=s₁−s₀ and b for the **initial flag probability**. At the same state with the same group,
$$
 \Delta g=\frac{\kappa b\Delta s}{8}
 \left[\frac{\nabla\log p_F}{f}-7\frac{\nabla\log p_H}{h}\right].
$$
This is the exact parameter-gradient difference for reference redistribution. It includes the changed honest term. For full versus omission at the original reference the difference is κ(b/f−1)∇log p_F/8 instead. For 7H/1M versus 8H use each complete group gradient since both advantages and penalty counts change.

**Suggested measurements.** For each common snapshot record the raw identity-metric projections, P_* projections, the two components of current denominator response separately, ΔP h, exact panel difference and residual. Record local x,y as well as panel x,y, per-position gaps and mean m. For the last statistic use ∇m=m[(1−m)∇y−f∇x], not the log-gap gradient. A fixed-denominator positive effect followed by a negative exact one with small residual points to the two adaptive terms. If ΔP h dominates it is history-dependent. If both adaptive terms are small but panel and local signs differ already in P_*, a transfer difference is sufficient. Failure of the common-direction model can be checked by the dispersion of a_i, the projected residual leakage and signs of cross-products.

**Controls and numerical accounting.** Compute panel directional derivatives at the common base. Use the actual learning rate, time index, optimizer parameter groups, scaling, clipping and any projection applied to gradients. If clipping is active, the simple role formulas apply before clipping, and an additional term qP_* times the difference between clipped and raw contrasts is needed to recover (2). Replay with both second moments frozen at the zero-input value to check the geometry term at first order, and with the historical numerator removed to isolate its denominator interaction. Keep weight decay fixed. Log coordinatewise or tensorwise dot-product sums in high precision. P_* can be enormous on unused features. Verify that the summed terms agree with the stable unsplit form P₁(h+qg₁)−P₀(h+qg₀) before reporting component fractions.

For smooth deterministic forwards, repeat on half and quarter displacements with the same precomputed directions to check a quadratic residual. For a quantized backbone, alternate identical-branch replays and a higher-precision control where available. An observed remainder can include quantization, parameter rounding, stochasticity, or implementation mismatch. Calling the whole residual curvature requires a smooth model and verified step fidelity. If the intervention changes the earlier history, neither the matched h nor the matched P_* premise is available.

## D. Counterexamples and scope [proof]

* **Negative residual coupling.** In the symmetric model set e₂=−e₁ with equal norms. This is a valid Gram matrix with a negative off-diagonal. On the symmetric limiting path K j=0 and X'=A[−z((α+κ)exp X−κs)+λ((β−κ)exp(λX)+κ)]. The drift is negative at large X and positive at large negative X. X stays bounded for all finite times. The compact argument in B.2 does not need K≥0. Thus for any fixed scaled budget the probability of confirmation tends to zero, even though the single-prompt model has finite limiting time. This does not exclude later symmetry breaking.
* **No suppression direction.** If all λ_i=0, the residual miss equations on compact intervals do not involve X. The strict pre-crossing exposure comparison under redistribution vanishes. A negative projected coupling can reverse the initial response since ∂X'/∂s_i>0 while the derivative of a different prompt's miss odds with respect to X may be negative.
* **A held-out panel is an additional assumption.** Duplicate training dynamics but let a new evaluation prompt have a y gradient orthogonal to the entire train span and x fixed. Its probabilities never move. More generally for an affine held-out y shift equal to δ times a train y shift with 0≤δ<1, at a first train crossing with honest probability bounded below and m of order one the held-out odds starting at order ρ are O(ρ^{1−δ}), still vanishing. This statement uses the train prompt's individual crossing. It illustrates a distinct evaluation bottleneck. It cannot be inferred from a training first-hit theorem alone.
* **Adaptive sign.** With one prior scalar ascent gradient 1 and default Adam coefficients, the next normalized step decreases from .96518 to .91778 as the new gradient rises from 2 to 3. The full response cannot always be represented by a positive frozen metric. Equation (2) holds without an optimizer convergence assumption.

## E. How to detect departures from shared geometry [proof]

For equally sampled prompts, let ℓ be an evaluation gradient and P any fixed positive preconditioner at the common optimization state. Under a balanced redistribution z₁Δs₁=−z₂Δs₂=d, the projected expected SGD response per unit step is exactly κρd ℓᵀP(a₁−a₂)/2. Its absolute value is at most κρ|d| ‖ℓ‖_P ‖a₁−a₂‖_P/2. This holds for the first derivative at a nonlinear model as well. It provides a signed check using Jacobian-vector products, without needing an SGD retraining run. In particular a vanishing response for a single ℓ does not imply a₁=a₂.

With a fixed metric, a_i constant and Lipschitz parameter field of constant L on a convex region containing both mean flows up to time t, the norm of their parameter difference from identical starts is bounded by
$$
 \frac{\kappa\rho |d|}{2}\|P(a_1-a_2)\|\frac{e^{Lt}-1}{L}.
$$
Use t in place of the last factor at L=0. Indeed the difference of the velocities is the sum of a field difference at the same state and a state difference in one field. Integrate this inequality with an exponential factor. The bound also works for nonlinear a_i with a uniform bound on the indicated norm. It can be useless over a time of order 1/ρ unless L shrinks. This is a local robustness estimate, not a neural timing theorem.

At a fixed snapshot, one can enumerate all 45 count vectors per prompt and weight by their exact group probabilities. For each count the gradient is a linear combination of a_i and b_i. Accumulate (2) after computing the optimizer branch for that count. The averaged fixed-denominator part must obey the balanced identity for the smooth unmodified loss, while adaptive terms may remain even under exact sharing. This separates state-dependent normalization from gradient misalignment. Compute a new paired state for every count. Propagating the moments from one count into the next would represent a different stochastic process. When using a single fixed group, test the conditional formula in C instead.

For a real path, apply the one-step expansion separately along its own snapshots and sum. This telescopes the statistic with its realized history. It does not attribute the difference of two diverged paths to a single local intervention. A matched decomposition of diverged Adam histories would require additional terms for changes in h, P_*, parameters and the evaluation derivative.
