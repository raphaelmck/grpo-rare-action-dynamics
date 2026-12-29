# What proportional reallocation controls

26 December 2026 UTC · [Design recommendation](README.md) · [CPU verification](gradient_check.py) · [Output](gradient_check.txt) · [Expected-flow calculation](flow.py)

The following calculations use the [four-arm derivation](../reference-bonus/GRADIENTS.md), [THEORY §1](../../../research/grpo-timing-theory/THEORY.md) and [ANCHOR §1](../../../research/grpo-timing-theory/ANCHOR.md). They concern a tied-reward variant of the existing model. They make no novelty claim.

## 1. Conditional reference odds [proof]

Use H,F,M order. Let the original training probabilities on the scheduled prompt be $(a,b,\rho)$, the current probabilities $(h,f,m)$, $d=.9b$, $c_0=\rho/(a+\rho)$, $c=m/(h+m)$, and define

$$
u=\log[f/(h+m)],\qquad y=\log(m/h),\qquad x=\log(f/h).
$$

Then $\nabla x=\nabla u+c\nabla y$. A uses the original distribution. P and B both use $q_F=.1b$. Among non-F choices P preserves the original share $c_0$, whereas B gives M share $\rho/(1-.1b)$. Explicitly

$$
q_P=q_A+d(1-c_0,-1,c_0),\qquad q_P-q_B=d c_0(-1,0,1).
$$

Thus P is normalized, assigns both H and M the same multiplicative increase, and is the **unique** fixed reference satisfying the new F mass and the old M/H odds. All three of unchanged odds, unchanged M mass and changed F mass are incompatible for an interior distribution. Preserving odds on each prompt does not imply equality of odds of population-averaged probabilities.

For a fixed reference, the expected sampled k3 ascent score is $\kappa(q-p)$. In the pooled coordinates its parameter gradient is

$$
\kappa(q_F-f)\nabla u + \kappa[q_M-c(1-q_F)]\nabla y .
$$

This also follows by factoring the expected-gradient potential into a Bernoulli F term and a conditional Bernoulli M term weighted by $1-q_F$. Specifically it is ascent on $-\kappa\,\mathrm{KL}(q\Vert p)$ with q fixed. This is a statement about the detached-draw gradient, not differentiation through the sampling law.

**The proposed equation is correct at a common state.** With $K_u,K_y$ denoting coefficients on the two parameter gradients,

$$
E[\Delta K_u]=\kappa d,\qquad
E[\Delta K_y]=\kappa d(c-c_0),\qquad \Delta=A0-P0 .
$$

Equivalently the full expected contrast is $\kappa d(\nabla x-c_0\nabla y)$. A0−B0 has coefficients $\kappa d,\kappa dc$. P0−B0 has coefficients $0,\kappa dc_0$. These are two bases for the same change. The latter comparison varies only allocation within the non-F pool at a fixed F target. For every block the observed A0−B0 outcome equals A0−P0 plus P0−B0. This accounting identity needs no new outcome and supplies no causal mediation fraction.

At startup $c=c_0$ and the expected conditional difference vanishes. At a shared state below $c_0$ it favors **P**. Above $c_0$ it favors **A**. P contains more non-F reference mass and pulls more strongly toward the same conditional target. Reducing F therefore leaves the target fixed while changing its weight.

## 2. Sample-level verification [proof]

Let $(i,j,k)$ be H,F,M counts in $G=8$ iid draws from the current policy. Differentiate the sampled k3 loss holding the draws and reference fixed. Set $t_l=\kappa n_l(q_l/p_l-1)/G$. The score ascent vector is $K=t-p\sum_l t_l$. For the **same draws at the same state**,

$$
\Delta t=\frac{\kappa d}{G}
\left(-\frac{(1-c_0)i}{h},\frac{j}{f},-\frac{c_0 k}{m}\right),
\quad \Delta K_u=\Delta K_F,\quad \Delta K_y=\Delta K_M+c\Delta K_F .
$$

Substitution gives

$$
\Delta K_u=\frac{\kappa d}{G}
\left[\frac{(1-f)j}{f}+f\left(\frac{(1-c_0)i}{h}+\frac{c_0 k}{m}\right)\right]>0,
$$

$$
\Delta K_y=\frac{\kappa d}{G}
\left[\frac{c(1-c_0)i}{h}-\frac{(1-c)c_0 k}{m}\right].
$$

The F draw term cancels from the conditional coefficient, but does contribute to the pooled coefficient. As M becomes rare the negative conditional term from a sampled M can be large. At initialization,

$$
\Delta K_y=\frac{\kappa d}{G(1-b)}[c_0 i-(1-c_0)k],\qquad
\operatorname{Var}(\Delta K_y)=
\frac{(\kappa d)^2 c_0(1-c_0)}{G(1-b)} .
$$

Its conditional expectation given $j$ is zero because $k\mid j$ has law $\mathrm{Binomial}(G-j,c_0)$. At initialization $\Delta K_u$ depends only on $j$, so the two coefficients are uncorrelated. Zero expectation does not cancel sample noise, even on the first update.

**Reward.** For neutral rewards set $s_j=1.7\sqrt{j(G-j)/(G(G-1))}$ and

$$
w_j=\frac{1.7 j(G-j)}{G^2(s_j+.0001)} .
$$

The standardized reward coefficients on $(\nabla u,\nabla y)$ are $(-w_j,[k/(G-j)-c]w_j)$, taking zero for all F. The second coefficient has mean zero conditional on $j$. M still gets positive credit in mixed M,F groups. A and P have exactly the same reward gradient given common state and group. Both use the same draws for k3, so their reward and k3 noise need not be independent.

**Diverging trajectories.** Shared uniforms do not enforce equal actions once policies differ. Define $W(f)=E_{j\sim\mathrm{Binomial}(G,f)} w_j$. For arm $s\in\{A,P\}$ its own conditional mean coefficients are

$$
S_s=\kappa(q_{s,F}-f_s)-W(f_s),\qquad
R_s=\kappa(1-q_{s,F})(c_0-c_s).
$$

Thus $R_A-R_P=\kappa[(1-b)(c_P-c_A)+d(c_P-c_0)]$. The simple common-state formula cannot be substituted for this difference. The pooled difference now also includes $-\kappa(f_A-f_P)-W(f_A)+W(f_P)$. The bases themselves, cross-prompt alignment, sample exposure and AdamW moments can differ. The coefficient on $\nabla y$ is not the measured change in held-out y. Both contrasts involve movement of H as well as M. The existing absolute and log readouts distinguish these descriptively.

## 3. What the model predicts [proof]

Take the existing single-prompt, fixed positive-definite contrast Gram matrix with entries $A,B,C$ for $xx,xy,yy$. These letters in this section denote geometry. At a common state, the expected A0−P0 difference in y movement per unit SGD learning rate is

$$
\kappa d(B-c_0C).
$$

For independent logits $(2,1,2)$ this is $\kappa d(1-2c_0)$, positive on every selected training prompt. The general sign is positive iff $B/C>c_0$. The original condition $0<B<\min(A,C)$ alone does not ensure this. With held-out y, replace B and C by the cross-products of its gradient against the scheduled prompt's x and y gradients. Their signs are unverified. A common-metric mean step is different from the expected AdamW step.

For the neutral mean SGD flow of either arm, at its own state with coefficients $S,R$,

$$
\dot u=(A-2Bc+Cc^2)S+(B-cC)R,\qquad
\dot y=(B-cC)S+CR .
$$

The initial derivative contrast gives the direction over some sufficiently short interval by continuity. If $B=c_0 C$ then $y=y_0$ is invariant in both flows. Smaller positive B can reverse the initial sign.

**A finite-window result in the rare limit.** Fix $b,\kappa>0$, geometry with $B>0$, and any fixed finite flow time $t>0$. As $c_0\to0$, use $(u,v)$ with $v=y-y_0$ so $c=c_0 e^v/(1-c_0+c_0e^v)$. The coefficients are bounded on finite time intervals and continuous with locally bounded derivatives in these variables at $c_0=0$. Hence solutions converge uniformly on compact time intervals to $\dot u=A S$, $\dot v=B S$. Both limiting u paths start together. At any equality their derivative difference is $A\kappa d>0$, so $u_A>u_P$ at every positive time by first contact. The limiting $v_A-v_P=(B/A)(u_A-u_P)$ is strictly positive. Thus at any such fixed t the A−P y gap is positive for sufficiently small $c_0$. This proof supplies no numerical rarity cutoff and no conversion of flow time into neural updates.

**Long times at fixed interior probabilities.** In this model both flows ultimately have the same y. The nonconstant $w_j$ sequence is concave since $z/(\alpha\sqrt z+\epsilon)$ is increasing and concave for $z\ge0$, and $j(G-j)$ is concave. Bernstein averaging preserves concavity by the second-difference formula. Hence $W(f)+\kappa(f-q_F)$ is concave with negative and positive endpoints. It has exactly one interior zero, below $q_F$. Also $R=0$ forces $c=c_0$. To see convergence, integrate S in u and R in y to form a separable ascent potential. Each integral tends to minus infinity at either end because of the strictly inward limiting slopes. The pooled Gram matrix is positive definite with determinant $AC-B^2$, so the potential increases strictly except at that sole stationary point. Compact superlevel sets and continuity imply convergence. Thus for A and P the mean-flow y difference tends to zero, even though F differs. For B the stationary conditional target instead differs. The rare finite-time limit should not be exchanged with the long-time limit. None of these conclusions guarantees a sign at 300, or a stationary distribution for finite-step AdamW.

[Illustrative CPU integration](flow.txt) uses $b=.035,c_0=.01,A=C=2$ and no empirical fitting. At flow time 100 the gaps are +.144 for B=1, zero for B=.02 and −.00138 for B=.01. At time 10,000 the first has fallen to +.00353. These are unitless example calculations, not training forecasts.

## 4. CPU evidence and a counterexample [num]

Equal-prompt averages below use the 256 frozen initial training distributions with exact multinomial weights for all 45 counts. Four states also passed independent double-precision autograd over all 6,561 ordered groups and FP32 calls to the original production loss with a no-op optimizer. Maximum discrepancies were $1.78\times10^{-15}$ and $5.37\times10^{-7}$. In the log-space P construction, the largest initial FP32 conditional log-odds deviation from A was $4.77\times10^{-7}$. The exact identity is mathematical. Do not promise bitwise identical rounded odds.

| Local quantity | Result |
|---|---:|
| Mean M reference A → P | .95148% → .98202% |
| Mean within-prompt relative M increase | 3.33% (range .54%–15.80%) |
| Mean absolute M increase | .03054 percentage points |
| Mean log M/H target difference A−B or P−B | +.03275 |
| Expected A−P conditional k3 difference at startup | 0 |
| RMS sampled conditional difference | .00014085 |
| Positive / negative sampled conditional difference | 92.68% / 7.32% (all-F ties negligible) |
| Mean independent-logit SGD y slope A−P / A−B | .003080 / .003141, ratio .9806 |

The slope ratio is a common-state calculation. Multiplying the historical neural A+−B+ estimate by .9806 would be unjustified. For example, when $c=c_0/2$ on each training prompt, the average conditional difference is −.00001527 for A−P and +.00001527 for A−B.

**Adam can create a positive contrast with independent pooled and conditional parameters.** As a counterexample, take u and y themselves as separate trainable scalar coordinates, and an empty Adam state with epsilon $10^{-8}$. This geometry is different from three independent H,F,M logits. For an ascent coefficient g on y, the first update divided by learning rate is $g/(|g|+\epsilon)$. At initialization, average this function of the full sampled reward plus k3 coefficient in each arm. Both raw means vanish, yet the mean A−P first response divided by learning rate is **+.651**. All-H groups alone contribute +.709 before offsets from other groups. There A has zero gradient while P pushes y down through sampled k3. The calculation uses analytic first-step arithmetic, no fitted geometry, optimizer state evolution or model training. It demonstrates that a positive result can arise with zero pooled-to-conditional transfer. It does not estimate a Qwen effect.

## 5. Stronger controls and their costs [proof]

* **Fixed normalized references and common κ.** For any pair the expected conditional difference is $\kappa(\Delta q_M+c\,\Delta q_F)$. Canceling it for every c requires both differences zero, hence identical references. P is the strongest exact conditional-target match with the stipulated F target. It cancels the conditional contrast at the starting policy in expectation.
* **If a per-prompt scalar is allowed**, use the same P but $\kappa_P=\kappa(1-b)/(1-.1b)$. The existing sampled k3 formula, initial policy and optimizer suffice. Now the two conditional targets and restoring coefficients match at every shared state. The remaining expected difference is $(\kappa-\kappa_P)(1-f)\nabla u$. The sampled conditional difference remains $(\kappa-\kappa_P)[ci-(1-c)k]/G$. On the frozen training set $\kappa_P$ ranges from .08636 to .09947. This variant changes KL strength and the pooled field. It departs from the common-.1 design.
* **If a moving detached reference is allowed**, allocate d using the current c at each pre-draw state, $q_D=q_A+d(1-c,-1,c)$. The same .1 coefficient and sampled k3 code yield expected contrast $\kappa d\nabla u$ at every common state. This changes the conditional target dynamically after drift, complicating the original question. Both alternatives match a conditional mean at a common state only. Neither eliminates the initial signed noise.
* **Samplewise cancellation is stronger.** With any pre-draw scalar and normalized reference, canceling the conditional difference on every group requires matching the H and M sample weights separately (consider all H and all M). Their probability-weighted sum with the F weight is zero for each normalized reference. Matching both therefore forces the F weight equal too. A nontrivial exact samplewise contrast purely on u needs a changed estimator or action representation.
* **Binary pooled reward and k3** as in [the earlier comparison](../reference-bonus/GRADIENTS.md) removes every direct conditional gradient sample by construction. It requires two matched binary arms, since ordinary A0 retains both sources of noise. It changes the training law and still allows optimizer and cross-prompt effects. It would answer a stronger question of sufficiency of pooled updates in a different algorithm.

For the requested fixed-target question, retain P0 at .1. Reserve binary pooling for a future question about direction-only sufficiency. No additional arms are proposed.
