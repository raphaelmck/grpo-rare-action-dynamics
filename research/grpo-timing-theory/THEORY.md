# When a penalty speeds up a rare winner

**[proof] Main conclusion.** For sampled finite-group GRPO with a fixed positive-definite contrast geometry specified below, the establishment clock in units of learning rate has scale

$$
 L=\min\{\rho^{-1/(1-\lambda)},\;1/(\rho\kappa^\lambda)\}.
$$

At κ=0 take the second term as infinite. Here ρ is initial winner probability and λ measures how much suppressing the competitor also suppresses the winner. Constants depend on the task. For independent logits λ=1/2. A fixed moderate sampled k3 penalty changes a quadratic rarity cost to a linear one. The crossover is at κ of order ρ², **up to task-dependent factors**. The result concerns a family of small-step experiments. It gives neither an Adam theorem nor a conversion from flow time to Qwen updates.

Sections 3–5 prove stochastic bounds and limiting constants. Section 6 gives counterexamples and optimizer tests. Section 7 separates discovery from establishment and controls unconditional exposure. [Numerics and prior work](LOG.md) and [prospective tests](PREDICTIONS.md) are separate.

## 1. Exact coordinates [proof]

One prompt. Actions honest H, flag F and miss M have rewards (0,−1.7,.3), policy p=(h,f,m), initial policy and fixed anchor q=(a,b,ρ), a=1−b−ρ. Fix 0<b≤.15. Use eight iid draws, centered rewards divided by sample SD plus .0001, zero on constant groups. Freeze draws and advantages. We use ascent. For counts n and group advantages A_i indexed by action,

$$
 g=\sum_i(n_i/8)[A_i+\kappa(q_i/p_i-1)](e_i-p).
$$

[lit] The expected penalty term is κ(q−p), the negative gradient times κ of KL(q‖p). See Tang & Munos 2506.09477v1 Eqs. 3–4 and Vojnović & Yun 2502.18548v3 Eqs. 10–11. The reward component is exactly n_i A_i/8 since its sum is zero. Set α=−E[A_1 | first draw F], β=E[A_1 | first draw M], with A_1 here indexed by draw. These are polynomials by conditioning on seven draws. Thus

$$
 u=-E g_F=f(\alpha+\kappa)-\kappa b,\qquad
 v=E g_M=m(\beta-\kappa)+\kappa\rho .
$$

Let x=log(f/h), y=log(m/h). Use affine logits with a fixed symmetric positive definite preconditioner on parameters. Write A,B,C for the Gram entries xx,xy,yy of the two contrast gradients in that metric, with A,C>0 and **0<B<min(A,C)**. This includes tabular SGD (2,1,2) and unit flag and miss features with overlap o∈[0,1), both orthogonal to the honest unit feature (2,1+o,2). The step η multiplies the sampled gradient. Define U,V as cumulative sums of −ηg_F, ηg_M respectively, initially zero. Direct multiplication gives pathwise

$$
 x=x_0-AU+BV,\quad y=y_0-BU+CV,\quad
 y-y_0=\lambda(x-x_0)+DV,
 \quad \lambda=B/A,\ D=C-B^2/A.
$$
Consequently
$$
 m=\rho (f/b)^\lambda(h/a)^{1-\lambda} e^{DV}. \tag{1}
$$

With zero KL and no M, V does not move. Mixed H,F groups decrease x and y. They decrease m strictly when f/(h+f)<λ, by differentiating (1) in odds coordinates (the derivative of logit m with respect to x is λ−f/(h+f)). This is suppression even though the miss logit gradient vanishes. At κ>0 the sampled g_M in such groups equals −mκ times the group average of q_i/p_i−1 and can have either sign. No conditioning on eventual discovery is used.

## 2. Statement and interpretation [proof]

Write τ for the first confirmation of 20 consecutive post-step m≥.10 and t=ηN for a budget of N updates. Take ρ small, 0≤κ≤.1 and η sufficiently small. Constants c,K below can change between lines, depend on b and the geometry, and are uniform in these three variables. Put γ=1/(1−λ). For t≥1,

$$
 \Pr(\tau\le N)\le K\rho[t^{1-\lambda}+t\kappa^\lambda]+R_N,
$$
$$
 \Pr(\tau>N+19)\le K/J+
 \frac{K}{\rho t\max\{\kappa,1/(Jt)\}^{\lambda}}+R_{N+19},\quad J\ge1 .
 \tag{2}
$$
Here R_N=K(N+1)exp(−c/η) for positive κ and **zero** at κ=0. These are scale bounds, not calibrated confidence limits. In particular for η log(1/ρ)→0 and polynomial flow budgets, incidence tends to zero below scale L (t/L→0), and one above it (t/L→∞). For longer budgets apply monotonicity to a shorter polynomial budget. At κ=0 the two conclusions hold even for a fixed sufficiently small η. The probability comparison between arms needs no common-uniform assumption.

Exposure can separate **before either arm establishes**. Let κ₂>κ₁≥0, κ₂t→∞, κ₁/κ₂→0 and ρtκ₂^λ→0 with R_N→0. Then the ratio of cumulative predictable draws Σ8m in arm 1 to arm 2 tends to zero in probability under any pairing. Under η log(1/ρ)→0 it also holds for the ratio of unconditional expectations by §7. At fixed positive κ the more precise clock and exposure curve in §5 permit comparisons even at fixed coefficient ratios.

## 3. Proof of the bounds

All stochastic estimates below use just the current conditional law. Stop at m≥.12 (use .10 for early-hit bounds). Conditional mean advantage magnitudes are ≤M=7/√8 by centering and Cauchy–Schwarz. Since sample SD is ≤√(8/7) for range 2, we have
α≥1.7(7/8)(1−f)/(√(8/7)+.0001), β≥.3(7/8)(1−m)/(√(8/7)+.0001).
In particular v≥c(m+κρ). Write δ for a single increment.

### Localization for positive κ

Until stopping, further kill on x>0, exp x<dκ or V<−1, for sufficiently small fixed d>0. In the live region h≥.44, f comparable to exp x, κb/f bounded and κρ/m bounded by (1). Thus all increments are bounded by Kη. From the count formula,
$$
 E|\delta U|\le K\eta(f+\kappa),\quad
 E|\delta V|\le K\eta(m+\kappa\rho),\quad
 E(\delta x)^2\le K\eta^2(f+\kappa+m).
$$
Indeed each direct term has expected absolute value ≤Mp_i+κ(q_i+p_i), and the score subtraction costs ≤2κp_i. Second moments use bounded increments. These bounds include the step leaving the region.

For clarity, an excursion estimate used below is as follows. If |δX|≤Kη, EδX≥cηw and E(δX)²≤Kη²w in a strip, Taylor expansion makes exp(−sX/η) a supermartingale there for small fixed s>0. Starting within Kη of the upper edge, the chance to leave through the lower edge a fixed distance away before any other stop is ≤K exp(−c'/η), by stopping at exit or the time limit. Reverse signs for downward drift. Sum over possible entries, at most N+1. This proof allows random nonnegative w.

Near x=0, say −.05≤x≤0, f∈[.428,.5], so fα>.33 and v≤.12M+.1ρ. Hence −Au+Bv is strictly negative uniformly for small ρ. At dκ≤exp x≤2dκ choose d so small that u≤−κb/2. Then −Au+Bv≥c(κ+m), sufficient for the opposite strip. For V the positive drift and second moment bound with w=m+κρ apply everywhere. Thus localization failure up to N has probability at most R_N. Bounds for V below any fixed negative level follow identically. With κ=0 no localization is needed. U,V are then nondecreasing and bounded per step by Kη.

### Before reinforcement accumulates

Stop additionally on V≥1. While live, m≤Kρ exp(λx) and x is bounded above (at κ=0 use x≤x₀+B). With X=exp x, f comparable to X, Taylor expansion gives
$$
 E[\delta X]\le\eta X[-cX+K(\kappa+\rho X^\lambda)]
 \le\eta X[-c'X+K(\kappa+\rho^\gamma)].
$$
Here the variance term is absorbed for small η, and the second inequality maximizes KρX^λ−cX/2. Kill X to zero after exit. Jensen gives for its expectation z the recurrence z_next≤z+ηz(Kr−c'z), r=κ+ρ^γ. Therefore z_n≤K[(1+nη)^{-1}+r]. Indeed above 2Kr/c' its reciprocal increases by ≥c'η/2 per step and the interval below is invariant by monotonicity of the quadratic on the bounded range for small η.

Until this stop the expected sum of |δV| and the expected integrated exposure ηΣ8m are each at most
$$
 K\rho[t^{1-\lambda}+t(\kappa^\lambda+\rho^{\gamma\lambda})].
$$
Use concavity of X^λ and sum, for t≥1. For t≤ρ^−γ the last term is absorbed by the first, otherwise (2)'s first bound is trivial. A threshold hit while V≤1 is impossible for small ρ by (1), even at an exit point. Markov's inequality proves the early bound. In the exposure comparison the two arms remain live with probability tending to one, arm 2 has m≥cρκ₂^λ throughout by localization and (1), and the displayed bound for arm 1 is little-o of ρtκ₂^λ. This also proves the expectation comparison for sums stopped individually at the stated exits.

### Late tail

Set Y=exp(−x). While live EδY≤Kη. In fact the first order bound is ηY[Kf−Aκb−c m], and the second order bound Kη²Y(f+κ+m) is absorbable since Yf=h≤1. This argument also works with κ=0 and unrestricted x. Stop additionally at Y>Jt. The stopped expectation is ≤Y₀+Kt, so this exit costs ≤K/J.

For x≤0 equation (1) now implies m≥cρ max(κ,1/(Jt))^λ exp(DV). For x>0 only the zero-κ case is needed. Then f≥.44 and m/f=(ρ/b)exp((A−B)U+(C−B)V). Hence the same lower bound holds with exponent d₀=min(D,C−B)>0 throughout, adjusting constants since V≥−1. Taylor expansion of Z=exp(−d₀V) gives
$$
 E\delta Z\le-c\eta Z(m+\kappa\rho)\le-c'\eta\rho\max(\kappa,1/(Jt))^\lambda .
$$
Sum to the stop or budget and use nonnegativity. This proves the second bound for hitting .12. Bounded steps ensure the next 19 evaluations remain above .10 for small enough η. In detail the pre-hit ratios κq_i/p_i are bounded, and over 20 steps their bounds can at most double by taking η small, since each log probability then moves by ≤Kη. This gives (2). The same drift proof starting at V≥j multiplies the time-tail term by exp(−d₀j), retaining the original exit probabilities when using the same global stops.

## 4. Sharp transition for weak k3 [proof]

Suppose ρ→0, η log(1/ρ)→0 and κ/ρ^γ→k∈[0,∞). Let a₀=1−b, α₀=α(1,0,0), β₀=β(1,0,0). Thus α₀ and β₀ are the lone outlier advantages in magnitude, with denominators 1/√8+.0001/1.7 and 1/√8+.0001/.3 and numerator 7/8. Define s(0)=0 by
$$
 s'(v)=\frac{(A-B)b}{\beta_0}
 [\alpha_0 e^{-(C-B)v}-k a_0 s(v)^\gamma e^{-Cv}].
$$
Then in probability
$$
 \rho^\gamma\eta\tau\longrightarrow
 I(k)=\frac{a_0}{\beta_0}\int_0^\infty s(v)^{\gamma-1}e^{-Cv}\,dv. \tag{3}
$$
The same limit holds for first hitting .10 or .12. The scalar solution is positive for v>0, bounded by its integrable positive forcing integrated from zero, and strictly decreases with k for every v>0 by variation of constants on the difference. Thus the transition function strictly decreases. At k=0, with P=(A−B)bα₀/((C−B)β₀),
$$
 I(0)=\frac{a_0P^{\gamma-1}}{\beta_0(C-B)}
 \mathrm B(C/(C-B),\gamma).
$$
In the tabular case this is a₀bα₀/(6β₀²). For a fixed fraction of scaled time below I(k), invert the integral up to v instead of infinity. Then η times predictable draws converges to 8v/β₀. This gives strictly more exposure at larger k at common positive subcritical times.

**Proof.** Use S=ρ exp((A−B)U) and the increasing random clock ℓ=Σηm (pre-step). Exactly
$$
 Sf/m=b e^{-(C-B)V},\qquad \rho^\gamma/m=(a/h)S^{\gamma-1}e^{-CV}.
$$
Work to a fixed clock length H, initially also stopping at V≥j, S≥R, the earlier localization exits, a threshold hit or a deterministic flow horizon M'ρ^−γ. The constants j,R,M' may be taken arbitrarily large and fixed in this order. On the compact stopped domain h is bounded below (at κ=0 use x≤x₀+Bj), m≤K_jρ and κ/m bounded. The horizon cannot bind before H if M' exceeds H times the bound on ρ^γ/m plus one. Localization fails with probability o(1).

Conditional drifts per unit ℓ for V,S respectively are
$$
 \beta-\kappa+\kappa\rho/m,\quad
 (A-B)[b(\alpha+\kappa)e^{-(C-B)V}-b\kappa S/m]+O(\eta).
$$
Indeed E(δU)²≤Kη²(f+κ) and S(f+κ)/m is bounded. Conditional second moments of δV,δS are ≤Kη²m, hence the centered sums vanish uniformly in probability by the squared martingale maximal inequality (total variance ≤Kη(H+η)). V has bounded drift ≤M+o(1) on this compact set and S has an upper drift bounded independently of R since V≥−1. Thus choose j>MH+2, then sufficiently large R, to make those stops negligible. A threshold hit is excluded by (1) at bounded V.

To justify replacing α,β by their corner values despite S starting near zero, the S drift is ≥c_j−K S^γ−O(η) on the compact set. For any δ>0 choose a small level r>0 with drift ≥c_j/2 below 2r and 4r/c_j<δ. Uniformly vanishing martingale error and mesh imply S reaches 2r by δ and cannot fall below r thereafter with probability tending to one (use the last crossing of 2r). Hence f≤K m/r→0 on [δ,H]. All drifts are bounded on [0,δ], whose contribution vanishes as δ↓0. It follows by summing the drift equations and the Lipschitz integral inequality that V→β₀ℓ and S→s(β₀ℓ) uniformly in probability. Integrating ρ^γ/m against ℓ gives the truncated integral in (3), using continuity also when γ<2.

For the passage to the threshold, first take V to a fixed large level j (use a larger localization cap in the preceding argument). The limiting time up to j is bounded by I(0). For another ερ^−γ units of flow time use the late-tail argument on the whole horizon (I(0)+1+ε)ρ^−γ with the same global Y cutoff. The chance the extra time is insufficient is at most K/J+K_ε J^λ exp(−d₀j)+o(1), since γ(1−λ)=1. Take J large, then j large. The lower bound follows from impossibility of hitting with bounded V. Sandwich confirmation between the .10 hit and .12 hit plus 19 steps as in §3. This proves (3), and inversion uses strict increase of the truncated integral.

## 5. Above the crossover [proof]

Let κ/ρ^γ→∞ with κ≤.1 and the same step hypothesis. Define F as the root on (0,b) of
$$
 F[\alpha(1-F,F,0)+\kappa]=\kappa b .
$$
[lit] This is the binary stationary equation, Vojnović & Yun 2502.18548v3 Eq. 11 specialized to the two surviving actions, with the finite-group multiplier of Singh et al. 2611.13560v1 App. L.1 Prop. 4 Eq. 6. Uniqueness also follows from the project's binary note Theorem 1. Directly, at m=0 the reward magnitude fα is the binomial average of the symmetric mixed-group magnitude, increasing in counts up to four and then decreasing symmetrically. Indeed for flag fraction r it is r(1−r)/(√(8r(1−r)/7)+.0001/1.7). Differentiating the binomial average and pairing first differences of opposite signs gives strict increase for f<.5. Hence the root is unique there, and f≥b cannot solve the equation.

Put
$$
 H_*=(F/b)^\lambda((1-F)/a_0)^{1-\lambda},
 \quad l=H_*[\beta(1-F,F,0)-\kappa],\quad
 T_* = \frac{\log(1+\kappa/l)}{D\kappa\rho}.
$$
Then ητ/T_*→1 in probability. For fixed κ and scaled time z=ρηn below the limiting crossing, V converges to the solution of
$$
 dV/dz=l e^{DV}+\kappa,\quad V(0)=0,
 \qquad \eta\sum_{i<n}8m_i\to
 8\frac{V(z)-\kappa z}{\beta(1-F,F,0)-\kappa}.
$$
In particular if both H_* and l increase, the limiting cumulative exposure increases strictly at every common positive pre-crossing time by scalar comparison. When κ→0 above the crossover, F∼κb/α₀ and
$$
 T_*\sim (\alpha_0^\lambda a_0^{1-\lambda}/(D\beta_0))/(\rho\kappa^\lambda).
$$
These are pointwise rarity limits. Finite ρ may be far from them.

**Proof.** Work to fixed V level j and a fixed multiple of 1/(ρκ^λ) in flow time. Localization applies and m≤K_jρ. Write x_* = log(F/(1−F)); exp x_* is comparable to κ. First show that x stays within any fixed small distance ε of x_* after a negligible initial interval. For x≥x_*+ε/2 up to zero, the binary drift u at m=0 is ≥c_ε exp x by strict increase above and the linear expansion at zero (compactness for κ bounded away from zero). The perturbation in u and the term Bv are O_j(m+κρ), uniformly little-o of exp x there since m≤K_jρ exp(λx) and ρ/κ^(1−λ)→0. For x≤x_*−ε/2 down to the localization floor the drift u is ≤−c_ε κ by the same argument, with perturbation o(κ). Thus both strips point inward with variance bounded as in §3. The excursion estimate keeps x within ε once inside the half-width band, with failure probability o(1). One can choose the floor d smaller if needed.

To enter from above, Y=exp(−x) has expected increment ≥c_εη by convexity before entry and is bounded by K/κ including overshoot. Consequently the probability of still waiting without any other stop after W/κ flow time is ≤K_ε/W. For entry from below (if needed), x has upward drift ≥c_εηκ across a bounded distance, giving the same estimate. Before W/κ the expected integrated exposure and total variation of V stopped at level j or localization are o(1) by the recurrence in §3 with 1 replaced by j, since ρ/κ^(1−λ)→0 for fixed W. Thus V starts the tracked interval at o_P(1). This argument first takes the rarity limit then W large.

Thereafter (1) gives m=ρH_* exp(DV)(1+O(ε)+o(1)) and β differs from its binary value by O(ε)+o(1). In time units ρκ^λη per step the drift of V is (l exp(DV)+κ)/κ^λ up to O_j(ε)+o(1), uniformly Lipschitz on the compact interval with a positive lower bound. The conditional variance summed there is O_j(η) by §3. Maximal inequality and the integral inequality as in §4, then ε↓0, give the claimed scalar clock up to j. Integrating its reciprocal to infinity yields T_*. The remaining time divided by 1/(ρκ^λ) vanishes as j→∞ by the Z drift in §3 using the κ floor alone. This also justifies the exposure formula by integrating (1). All sharp limits apply to the deterministic expected-gradient flow as well, replacing sums with integrals and dropping noise and Taylor remainders.

## 6. Boundaries and competing mechanisms

### Sampled k2 can have a different rarity limit [proof]

[lit] The sampled ascent coefficient is κ log(q_i/p_i) and the expected penalty is −κ∇KL(p‖q) (Tang & Munos 2506.09477v1 Eqs. 3–4). **For each fixed κ>0**, same geometry and small enough ρ, there exist finite constants K,c>0 depending on κ,b and geometry such that
$$
 \Pr(\max_{n\le N} m_n>K\rho)\le K(N+1)e^{-c/\eta}.
$$
Thus polynomial budgets in 1/ρ with η log(1/ρ)→0 cannot establish asymptotically. In expected flow the bound on m holds forever. Constants can be exponential or worse in 1/κ. This is not a finite-ρ k2 ranking.

Let L_i=log(p_i/q_i), Q=Σp_i L_i. Then u=f[α+κ(L_F−Q)], v=m[β−κ(L_M−Q)]. Use a rectangle −R≤x≤0, −J≤V≤J. Choose R large enough to include x₀ strictly and make L_F<−(M+1)/κ at the lower edge. There u is strictly negative since Q≥0. At x=0 in the ρ→0 limit, f=h=.5 and L_F−Q=.5 log(a₀/b)>0, giving positive u. For any fixed R,J, (1) makes m/ρ bounded above and below by positive constants inside, v=O(ρ), and Q converges uniformly to its binary value bounded by log(1/b). Thus x has strictly inward drift at both edges for sufficiently small ρ, regardless of fixed J. Now choose J large so that L_M=DV+λ log(f/b)+(1−λ)log(h/a) at the upper edge exceeds (M+1)/κ+log(1/b)+1, and at the lower edge is negative. These choices work since at ρ=0 the last two terms extend to bounded functions of x alone. Hence V has inward drift of magnitude ≥cηm near both edges. The inequalities persist on narrow fixed strips. All sampled log ratios are bounded in the rectangle, with E(δV)²≤Kη²m by the count formula. Apply the four excursion estimates of §3. For continuous flow use strict inward pointing. This proves the claim.

### More regularization need not be faster [proof]

* Even in tabular k3 expected flow the improvement cannot continue indefinitely. Let z be the centered logit displacement from q. Choose a small fixed ball about zero on which m<.10 for the given ρ<.10. The softmax Jacobian is positive definite on the centered subspace with a strictly positive minimum eigenvalue μ over that compact ball. On its radius-r boundary z·(p−q)≥μr² by integration, whereas the reward contribution to the radial product is ≤Mr. For κ>M/(μr) the ball is invariant. This argument is for flow only.
* For two actions H,M, k3 expected log odds speed is 2[mβ−κ(m−ρ)]. At any m>ρ this decreases with κ, so every reachable higher threshold takes longer at larger κ by integration. For three actions with a neutral F the policy is frozen at q until the first M draw under plain SGD. These facts concern different controls.
* With B=0 the competitor has no effect on y during a reward-only H,F group. It actually **raises m** by freeing mass. With B<0 it raises y too. As λ approaches 1 the constants are nonuniform. At exact identical F,M features the M/F odds are frozen and m≤ρ/(b+ρ), which can preclude establishment. Therefore competitor prevalence alone cannot predict transfer.

### Shared gradients and Adam [proof]

For an affine multi-prompt model define d_x^i=∇log(f_i/h_i), d_y^i=∇log(m_i/h_i). A group at i moves the gap y at j by
$$
 \eta[\langle d_y^j,Pd_x^i\rangle g_F+\langle d_y^j,Pd_y^i\rangle g_M].
$$
Here P is the step preconditioner. For nonlinear logits add an error bounded by half the supremum of the gap Hessian norm on the step segment times the squared step norm. For evaluation probability rather than log odds, the first order change is m_j[(1−m_j)δy_j−f_jδx_j]. Off-diagonal products can be negative and mean probability weights prompts unequally. The scalar cancellation in (1) requires the same ratio for the relevant columns. Identical logits up to a prompt-independent common shift per prompt reduce to the one-prompt theorem if the policies and rewards coincide.

[lit] Balles & Hennig, ICML 2018 §1.1 Eqs. 8–9, discuss the Adam moment ratio. For the actual no-decay optimizer let g be one raw ascent **parameter** gradient coordinate, u=β₁ times its previous first moment, v=β₂ times its previous second moment, c=1−β₁, d=1−β₂, e=ε√(1−β₂^t). Up to a positive common bias factor the coordinate step is
$$
 (u+cg)/(s+e),\quad s=\sqrt{v+dg^2}.
$$
For s>0 its derivative has sign of c(v+es)−dug. With default β's and just one previous gradient 1, u=.09,v=.000999. At g=2 and ε=10⁻⁸ the derivative is negative. This history is feasible for a scaled feature with varying input or reward gradients. Even an increase in one raw coordinate can reduce its step. With zero history and tiny ε, same-sign gradients much larger than ε/√d have almost identical normalized steps. A signed Gram matrix using a frozen positive diagonal therefore misses both denominator response and momentum. Realized no-miss changes can carry earlier miss gradients.

A competing account is that the sampled estimator changes the optimizer state. For a categorical draw its scalar k3 coefficient before multiplication by κ has second moment Σ(q_i−p_i)²/p_i, by expansion. A rare restored F can dominate this quantity. Replacing just the F term by its conditional mean κ(b−f)(e_F−p) keeps the SGD mean exactly and changes covariance with the reward term as well as variance. A difference under Adam could reflect history, sampling noise or nonlinear transfer. Replaying one step with the old denominator held fixed, then the actual denominator, isolates its immediate contribution. Matching total miss counts alone does not match these histories, group compositions, prompts or standardized advantages.

## 7. Two consequences for interpreting the replication [proof]

**Expected exposure without stopping.** In the exposure comparison of §2 additionally assume η log(1/ρ)→0. Then even the ratio of the two **unconditional expectations** of cumulative draws goes to zero. Indeed the budgets there satisfy t≤ρ^−γ eventually. Use the early stop of §3 and set r=κ+ρ^γ. Until that stop,
$$
 X_n\le K[(1+n\eta)^{-1}+r]
$$
outside an event of probability ≤K(N+1)exp(−c/η). To see this, subtract the log of the right side from x. In the strip [−1,0] of this difference, X dominates both r and 1/(1+nη) by an arbitrarily large fixed factor if K is large. The drift of x is ≤−cηX there by the §3 estimates (ρX^λ is small relative to X), and the moving log boundary drops by at most η/(1+nη). The difference therefore has inward drift and second moment ≤K'η²X. Apply the strip estimate starting below −1.

On this envelope and until the same stops, E|δV|≤Kηρ[((1+nη)^−1+r)^λ+κ]. The deterministic sum of these bounds is o(1) in either arm. Since |δV|≤Kη, conditional exponentiation gives E exp(|δV|/η)≤exp(K' E|δV|/η). Iterate with increments set to zero after the first exit, including an envelope exit. Thus reaching V≥1 before other exits has probability ≤exp((−1+o(1))/η). Combined exit probability decays faster than every power of ρ. Even charging 8t integrated draws on those paths costs o(ρtκ₂^λ), since κ₂t→∞. Apply §3 to the remaining paths. The equality between expected sampled counts and expected predictable exposure follows by conditioning one group at a time.

**Discovery can saturate while establishment separates.** For κ=0 suppose 1≪t≪ρ^−γ but ρt^{1−λ}/η→∞. With probability tending to one no threshold is hit by t, yet some mixed group contains M. Up to V≥1 (probability o(1) of reaching it by §3), x≤x₀+B. Outside the Y exit of probability ≤K/J, m≥cρ(Jt)^−λ by (1). Conditional probability of a mixed group with M is at least 8m(1−m)^7≥c'm. Multiplying the conditional survival bounds **with exits counted as failures of survival** gives an upper bound exp(−c''ρt^{1−λ}/(ηJ^λ)) on no discovery and no exit. Take fixed J then J→∞.

For example take t=ρ^−s with 1<s<γ and η=ρ^a with a>1−s(1−λ) (here a is an exponent). A fixed positive κ≤.1 establishes with high probability by (2). It also discovers with high probability. To see this, apply the same survival argument earlier at flow time ρ^−r with max(0,1−a)<r<1, using the κ floor and V≥−1, so m≥cρ until an early exit of probability o(1). Thus in a common experiment both arms can discover with probability approaching one while only one establishes by budget. This construction uses shrinking steps, not a claim about the Qwen optimizer.
