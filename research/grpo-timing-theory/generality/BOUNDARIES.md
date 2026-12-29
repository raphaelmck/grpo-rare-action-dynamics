# What controls the exponent, and where the argument fails

All algebra below is [proof]. Unless specified, the update has the nonnegative extreme coefficients of centered sampled groups in [CORE](CORE.md). These examples do not rely on replacing a sampled gradient by the mean field.

## 1. Evolving geometry

**Smooth network realization.** Use two Euclidean parameters initially zero,
$$
 x=x_0-\theta,\qquad y=y_0-H(\theta)+\sqrt c\,\psi ,
$$
where $0\le H'\le L$ and $c>L$ is positive. The instantaneous Gram entries are $1,H'(\theta),c+H'(\theta)^2$, uniformly positive definite. Define $U=\sum-\eta g_F$, $V=\sum c\eta g_M$ and $R=\sum\eta H'(\theta)g_M$. Exact SGD gives $\theta=U-R$, $\sqrt c\,\psi=V$. Hence $0\le R\le LV/c$ and $W=V+H(U)-H(U-R)\ge V$, with $W\le V+LR$. The clock theorem applies directly, with no Taylor remainder over long horizons. In particular with
$$
 H_\ell(u)=\tfrac12u+(\ell-\tfrac12)(u-\arctan u)
$$
the initial probabilities and **entire initial Gram** coincide for all $\ell$. Choosing $c=2$ and $\ell=1/4,5/8,1,5/4$ gives powers $4/3,8/3$, exponential delay, and asymptotic failure, respectively. All use the same optimizer. At fixed bounded reinforcement the change in $\theta$ differs from U by a bounded amount. The relevant limiting geometry is that encountered during prolonged suppression. The Gram near a final trained solution need not be that geometry.

**A genuinely state-dependent preconditioner.** Train x,y directly with SPD matrix
$\left(\begin{smallmatrix}1&l(x_0-x)\\l(x_0-x)&c\end{smallmatrix}\right)$.
Let $0\le l\le L$ have finite total variation D on the line. Set $H(u)=\int_0^u l(v)dv$ and keep the preceding U,V, with $R=\sum\eta l(x_0-x)g_M$. Then
$$
 W=V+H(U)-\sum_n l(U_n-R_n)\Delta U_n,\qquad
 |W-V|\le D(LV/c+K\eta).
$$
Indeed the intervals $[U_n,U_{n+1}]$ partition the integration range. For each integration point w, its sampled argument lies between $w-LV/c-K\eta$ and w. Integrating variation over these moving intervals and exchanging integrals gives the bound (a variation measure including jump values can be used, or take the variation of the function along ordered points). Take c larger than both $L^2$ and $(1+D)L$. This satisfies the residual condition. This example includes slow approach to a limit. A predictable scalar multiplier uniformly bounded above **and away from zero** can also multiply all updates in either construction, by including it in the increments. The drift comparabilities remain uniform.

**What an asymptotic matrix misses.** At the critical slope one, consider $H(u)=u+c_1[\log(1+u)+1/(1+u)-1]$ for $u\ge0$, continuing with slope one below zero. This is continuously differentiable. The derivative tends to one and equals one at the origin for every $c_1\ge0$. Use the same sufficiently large c for a bounded set of choices. Since $F'(u)\asymp(1+u)^{-c_1}$, the cases $c_1=0,1,2$ give respectively exponential, double exponential and asymptotic failure. Below slope one, $H(u)=\lambda u+c_1\log(1+u)$ (extend with a bounded nonnegative slope) gives
$$
 T=\Theta_P\big(\rho^{-1/(1-\lambda)}[\log(1/\rho)]^{c_1/(1-\lambda)}\big)
$$
for $c_1\ge0$. This follows by comparing F to $e^{(1-\lambda)u}(1+u)^{-c_1}$ at large u and substitution. Convergence of the local coupling by itself does not justify a constant prefactor.

**No limiting exponent.** In the smooth realization, alternate $H'$ between $1/4$ and $1/2$ on successive intervals ending at $u_j=2^{2^j}$, smoothing each join over one unit while staying between these values. Then $\log F(u)=u-H(u)+O(1)$ by derivative bounds. At $\rho_j=1/F(u_j)$ the clock theorem gives $\log(1+T)=u_j+O_P(1)$, since F grows at a rate bounded above and below exponentially on translated intervals. The average slope at those endpoints alternates asymptotically. No single exponent exists. Conversely a periodic derivative with bounded primitive after centering gives the power of its average, even without pointwise convergence.

## 2. Adaptive normalization can change the regime

Take two draws with detached centered rewards. On mixed pairs the gradient is a positive multiple of one of $-d_x,d_y,d_y-d_x$, with $d_x=(2,1)$, $d_y=(.5,2.6)$ in two trainable coordinates. Use the coordinate sign of this sampled gradient as the direction, zero on zeros. This is a memoryless normalization, formally the zero-memory, zero-offset Adam rule with that zero convention. Compare orthogonally rotated features in a basis with first axis along $d_x$. Both raw Grams are exactly $(5,3.6;3.6,7.01)$. Raw SGD has exponent $1/(1-.72)$ in either basis. In the following table each entry is the change of (x,y) per step size under sign normalization.

| Pair | Original | Rotated |
|---|---|---|
| H,F | (−3,−3.1) | $(−\sqrt5,−3.6/\sqrt5)$ |
| H,M | (3,3.1) | $(\sqrt5,8.3/\sqrt5)$ |
| F,M | (−1,2.1) | $(−\sqrt5,1.1/\sqrt5)$ |

For each basis put the negative x changes into U, the positive ones into R, set $\lambda_s$ to the ratio of the two H,F changes, and use $W=V=y-y_0+\lambda_s U$. Thus V increases precisely on mixed M events and U on mixed F events, by fixed positive multiples of η. In either basis $0\le R\le qV$ with $q<1$. The hypotheses of CORE hold. In the original basis $\lambda_s=31/30$, so **eventual success probability tends to zero**. In the rotated basis $\lambda_s=.72$, giving polynomial emergence. This holds for sufficiently small fixed positive denominator offsets as well, with the perturbed slope in the power. Indeed all strict increment inequalities persist by continuity for these three fixed gradients. In the rotated basis the exactly zero coordinate remains zero. Raw gain and initial probabilities alone cannot diagnose the regime. This supplies no theorem for the standard positive-memory Adam recursion, where an all-equal group can still move the parameters.

[proof, existing context] A fixed scalar decay toward initial logits can cap displacement. For any direction with bounded norm K, offsets updated by $w^+=(1-\eta d)w+\eta g$, $w_0=0$, $0<\eta d\le1$, satisfy $\|w\|\le K/d$. Bounded contrast gradients then preclude a fixed hit at sufficiently small rarity. For Adam with $\beta_1^2<\beta_2$ and bias correction the direction is bounded in fixed dimension. Apply Cauchy–Schwarz to the exponentially weighted sum with factors $(\beta_1/\sqrt{\beta_2})^j$ and $\sqrt{\beta_2}^j g_{t-j}$, and use $1-\beta_1^t\ge1-\beta_1$. This applies to decay of offsets with fixed d. It does not describe the archived zero-decay neural runs.

## 3. Sampling, gaps and schedules

* **Growing groups without a fixed stabilizer can change the exponent.** Choose independent contrast coordinates ($A=C=1,B=0$), fixed distinct rewards, $b=.15$, threshold .1, sample SD without offset, $G=\lceil\rho^{-4}\rceil$, fixed small positive η. Then $T=\Theta_P(\rho^{-1/2})$ in updates or rate time, whereas the fixed-G power is one.

  To verify this, x decreases and y increases, so m increases, f decreases and h is bounded below before the hit. Up to $\lceil\rho^{-1}\rceil$ updates, with probability tending to one the empirical frequencies all differ from their current probabilities by at most $\rho/4$, by conditional Hoeffding bounds and a union bound. On this event the empirical variance is comparable to $f+m$ by the pairwise variance identity and the large H fraction. The y increment is comparable to $\eta m/\sqrt{f+m}$ and when $f\ge m$ the negative x increment is comparable to $\eta\sqrt f$. While $f\ge m$, partition f into dyadic bands down to rarity. In each band x spans at most a constant since h stays bounded below. Summing the upper times $K/\sqrt f+O(\eta)$ over these bands gives $O(\rho^{-1/2})$. Once $f<m$, use increasing dyadic bands of m and the same argument for y. These bounds fit inside the initial step horizon. Until $m$ reaches $2\rho$, y increases at most $K\eta\sqrt\rho$ per step. Reaching that level requires a fixed positive change since $h_0\to.85$ and $h\le1$. This gives the lower bound. The cost in **draws** grows by the group-size factor.
* Without a reward gap, the V drift can disappear. For a neutral M tied with H and centered groups at zero KL, $g_M$ can be positive only in groups containing F. For a concrete failure take ordinary REINFORCE with incumbent baseline and orthogonal contrasts. Only F gives an update, with $\Delta y=\eta D f_M$ where $D=r_H-r_F$ and $f_M=m$, and $-\Delta x=\eta D(1-f)$. This example alone does **not** preclude eventual success. To see the time change rigorously, before $m$ reaches $2\rho$ each F sample increases y by at most $2\eta D\rho$, so at least $c/(\eta\rho)$ F samples are needed when $b=.15$. Each earlier F draw decreases x by at least $\eta D(1-b)$. The last required wait thus exceeds every polynomial update horizon with high probability at fixed step by the geometric law. A strict superiority gap is sufficient to avoid this bottleneck. More generally multiplying all rewards and the baseline in ordinary REINFORCE by a rarity-dependent positive factor rescales the effective step, so uniform gap hypotheses matter.
* A group of one with group centering has zero update. A predictable bounded baseline in ordinary REINFORCE is different. An action-dependent baseline equal to the reward makes even an otherwise superior action inert. Very small scalar gains can change powers by changing the clock. For deterministic varying steps the proof of CORE §1 uses sums of steps and a uniform upper bound (use that bound in the lower-exit exponent). It applies at deterministic horizons with unbounded cumulative step. For summable gains and bounded directions, logit changes stay bounded and no fixed hit is possible at small rarity. A conversion to raw updates needs the schedule.
* The softmax score is used to verify the drift conditions. The theorem itself uses only actual log odds, so any sampling law and bounded update with those same conditional inequalities suffices. Pure exploration data with a different sampling law and uncorrected updates need not satisfy them. For instance, sample H,M comparison groups exclusively and increase y by a fixed positive amount each update with x fixed. Time is logarithmic in inverse rarity.

## 4. Sharing and unresolved scope

Duplicate prompts with identical logits, rewards and parameters follow precisely the same stochastic law as one prompt. For disjoint trainable blocks with fixed positive scheduling probabilities, each prompt runs its own clock on a binomial number of visits. Hoeffding bounds transfer each exponent unchanged to global time. For a finite set the time until **each has first hit** has exponent given by the largest individual exponent by a union bound, without a claim about simultaneous sustained hits.

An exact obstruction for held-out transfer is $x_i=x_0+u$ for train and test, $y_{\rm train}=y_0+v$, $y_{\rm test}=y_0\pm v$. With zero initialization and centered groups, v is nondecreasing. All local Grams and probabilities coincide initially. The positive copy shares the train hit, while the negative copy has $m_{\rm test}\le e^{y_0}$ forever. The cross-input gradient sign decides the outcome. [SHARED §2](../SHARED.md) treats a different jointly rare two-prompt regime with an explicit positive transfer kernel. Its restrictions are not a general fixed-competitor result.

**Discarded shortcuts.** An initial Gram extrapolation fails already for a smooth two-parameter model. Final geometry and pointwise convergence cannot resolve marginal slopes. Equality of raw Grams cannot ensure equivalence under adaptive normalization. Substitution of the deterministic mean field misses the fixed-step random law and infinite mean. The multiple-loser argument uses a common inferior reward to make each suppression increment nonnegative. With distinct inferior rewards, an intermediate loser can receive a positive update against a worse one. A scalar maximum, an average coupling, and unconditional extension to distinct rewards have no justification here. Whether an alternative proof removes the residual margin in CORE §4 remains open.
