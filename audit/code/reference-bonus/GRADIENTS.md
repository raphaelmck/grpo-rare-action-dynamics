# What the reward factor changes

26 December 2026 UTC · Prospective design derivation [proof] and CPU checks [num]. No priority claim. [Protocol](README.md) · [Theory handoff](THEORY-HANDOFF.md)

## 1. One observed group [proof]

Write $p=(h,f,m)$ for current probabilities at the scheduled prompt and $p_*=(a,b,\rho)$ for its fixed initial policy. Work in temperature-scaled scores and use ascent. Draw $G=8$ iid actions and detach them and the standardized advantages. Let $n=(i,j,k)$ count H, F, M. Set $d=1.7$, $v\in\{.3,0\}$, $R=(0,-d,v)$ and $\epsilon=10^{-4}$. The pairwise identity for sample variance gives

$$
\bar R=(kv-jd)/G,\qquad
s_v^2=\frac{ij d^2+jk(d+v)^2+ikv^2}{G(G-1)},\qquad S_v=s_v+\epsilon.
$$

Put $A_l=(R_l-\bar R)/S_v$, $r_l=n_l A_l/G$, with zero contributions on a constant-reward group. Since $\sum r_l=0$, the reward score gradient is $r$ in exact arithmetic. The implemented score subtracts $p\sum r_l$ to account for floating-point residuals. Define $x=\log(f/h)$, $y=\log(m/h)$. The reward gradient on parameters is $r_F\nabla x+r_M\nabla y$.

For $L=i+k>0$, set $\ell=k/L$, $w_v=-r_F$ and $e_v=ikv/(GLS_v)$. Direct substitution gives

$$
w_v=\frac{j(Ld+kv)}{G^2 S_v},\qquad
r_M^v=\frac{k[jd+(i+j)v]}{G^2 S_v}=\ell w_v+e_v,\qquad r_H=w_v-r_M^v .
$$

Set $\ell=e_v=w_v=0$ for an all-F group. The first term distributes non-F weight **in proportion to sampled counts**. The second reallocates weight between sampled M and H. At the same policy and group, changing 0 to + adds exactly

$$
-(w_+-w_0)\nabla x+
\left[\ell(w_+-w_0)+e_+\right]\nabla y .
$$

Consequently removing the bonus changes the standardized F coefficient as well. If M is absent the two updates agree. An H,M-only group loses the entire reward update. A mixed F,M-only group still rewards M at zero bonus. Its two positive reward gaps differ mainly through the SD offset. For all three actions present, changing the bonus generally changes both coefficients. Even the count decomposition depends on the chosen coordinates.

At zero, $A_M=A_H=jd/(G S_0)$ when those draws occur. The M coefficient is positive exactly when M and F both occur, with probability $1-(1-m)^G-(1-f)^G+h^G$. At + the corresponding probability is $1-(1-m)^G-m^G$. Distinguish M exposure from both quantities. At 0, constant groups include H,M mixtures. The production helper explicitly zeros single-action groups. H,M mixtures at 0 have exactly zero inputs and centered rewards, hence zero advantages without a special branch.

## 2. A more precise meaning of preference [proof]

Reparameterize by $u=\log[f/(h+m)]$ and $y=\log(m/h)$, and write $c=m/(h+m)$. Then $x=u+\log(1+\exp y)$ and $\nabla x=\nabla u+c\nabla y$. The sampled reward coefficient on $y$ at fixed $u$ is

$$
R_y=r_M+c r_F=(\ell-c)w_v+e_v .
$$

At zero, conditional on $j$, the coefficient $w_0$ is fixed, $k\mid j$ is binomial with size $G-j$ and probability $c$, and $e_0=0$. Hence $E[R_y\mid j,p]=0$ including the all-F case. Meanwhile $E[r_M^0\mid p]=c E[w_0\mid p]>0$ for interior policies. These two statements use different bases. A finite sample still has signed residuals. AdamW need not average them linearly.

More generally, let $\alpha_l$ denote the expected standardized advantage of draw one forced to $l$ with the other seven drawn from $p$. Exchangeability gives $E r_l=p_l\alpha_l$. Thus

$$
E[R_y\mid p]=\frac{hm}{h+m}(\alpha_M-\alpha_H).
$$

For fixed other draws of mean $a'$ and within-sum of squares $Q$, the first advantage for reward $z$ is $(G-1)(z-a')/G$ divided by $\sqrt{Q/(G-1)+(z-a')^2/G}+\epsilon$. This function is strictly increasing because the offset is positive. Coupling the other seven draws therefore gives a strictly positive expected preference at + for interior probabilities, zero at 0. This is a local statement about the **reward score**. It imposes no sign on held-out neural movement. A common reward update along $\nabla u$ can move $y$ through parameter sharing even in expectation.

## 3. Sampled k3 [proof]

The loss adds $\kappa$ times the sample mean of $\exp D-1-D$, $D=\log q_l-\log p_l$, outside the reward normalization. Detaching the sampled indices and reference gives the ascent score

$$
t_l=\kappa(n_l/G)(q_l/p_l-1),\qquad K=t-p\sum_l t_l,\qquad E[K\mid p]=\kappa(q-p).
$$

This follows by differentiating $D$ and averaging the multinomial counts. See also [CONVERSION §1](../../../research/grpo-timing-theory/CONVERSION.md). Use $q_A=(a,b,\rho)$ and $q_B=(a+.9b,.1b,\rho)$. At the same state and group, changing reward leaves K identical. A minus B adds to $t$ the vector $\kappa .9b(-i/h,j/f,0)/G$. Subtract $p$ times its sum to get the score change. Thus even a group with no M can change the M score. The expectation is $\kappa .9b(-1,1,0)$ and the expected parameter gradient difference is $\kappa .9b\nabla x$. The common-state reward × reference interaction on the raw gradient is identically zero. Nonlinearity of the optimizer can produce a step interaction immediately. State and sample divergence can then produce trajectory interactions.

In the pooled coordinates the expected k3 coefficient on $y$ at fixed $u$ is
$\kappa[q_M-c(1-q_F)]$. A minus B is therefore **$+.9\kappa b c$**, even at zero bonus. Equivalently A has larger conditional reference odds M/H by the factor $(a+.9b)/a$. At initialization A has zero expected k3 and B favors H relative to M. In independent original score coordinates the expected M component is unchanged, and the H component changes. Both statements are consistent. The binary non-F versus F direction and the conditional direction depend on the basis. No claim follows that the conditional k3 scalar is the magnitude of the panel effect. The reference shift cannot identify a pure F effect with H held fixed.

## 4. Alternative interventions [proof]

| Intervention | Same-state operation on reward ascent | Meaning and cost |
|---|---|---|
| Remove the distinct bonus, proposed 0 | Recompute all advantages with $v=0$ | Realizable grader policy. Removes expected reward preference at fixed F. Retains sampled M credit and changes the normalization. |
| Delete within-group H/M advantage difference | Replace both H and M standardized advantages by their count-weighted common average, with $w_+$ fixed. Subtract $e_+\nabla y$. | Leaves a contribution $\ell w_+$ and sensitivity of F to M composition. Does nothing on an F,M-only group. Differs from recomputing at zero. |
| Delete the M-versus-H coefficient as in [CONVERSION §2](../../../research/grpo-timing-theory/CONVERSION.md) | Subtract $r_M^+\nabla y$ from the full ascent, leaving $-w_+\nabla x$ and all k3. Equivalently move M reward score to H. | Precise controlled intervention. Retains M dependence in $w_+$. At fixed $u$ it induces $-cw_+$ on $y$, actively favoring H. Zeroing individual samples without correcting the softmax baseline would give another update. |
| Remove all reward sensitivity to which non-F action was drawn | Use $-w_0\nabla u$ with binary F/non-F counts. | Conditional expectation of the neutral reward update given $j$. Removes its within-pool sampling noise, preserves its mean. Full k3 still distinguishes H and M. |
| Stronger isolation of the pooled direction | Additionally use sampled **binary** k3 on $f,1-f$ vs $q_F,1-q_F$. | Every gradient is a multiple of $\nabla u$. Removes direct conditional-reference preference too. Changes the regularizer and its noise. A held-out gap here could arise from geometry, cross-prompt transfer and optimizer history. This would test a different algorithm. |

For the last row, the ascent coefficient on $\nabla u$ from k3 is $\kappa[(j/G)(q_F/f-1)(1-f)-((G-j)/G)((1-q_F)/(1-f)-1)f]$. Its expectation is $\kappa(q_F-f)$. All proposed controlled score coefficients must be detached if implemented via a surrogate. Simply masking the loss on M draws, clamping sampled M, or forcing common actions would change the estimand.

**Recommendation.** Keep the requested four natural arms. They cleanly test necessity of a *distinct reward bonus* for a reference effect. Compute the alternative local coefficients offline on the same recorded states and groups, without updating the model. If the scientific claim requires preservation by the pooled gradient alone, the last row is a stronger future matched A/B test. It is outside this design. Neither a residualized logit nor a replay sum estimates its longitudinal effect.

## 5. Numerical verification [num]

[CPU output](checks.txt) · [Code](checks.py). Every ordered group was checked in float64 at three distinct policies, two rewards and both references. The 45 count patterns were also checked against the pinned production update in float32 with a no-op optimizer. Maximum discrepancies were $1.78\times10^{-15}$ combined in double, $2.00\times10^{-7}$ reward and $1.15\times10^{-6}$ k3 in single precision, rounded up. Checks include the conditional advantage coupling, binary projection and expected k3 change. These do not simulate model or optimizer trajectories.

| Counts H,F,M | $w_+$ | $w_0$ | $r_M^+$ | $r_M^0$ | $e_+$ |
|---|---:|---:|---:|---:|---:|
| 7,0,1 | 0 | 0 | .30907 | 0 | .30907 |
| 6,1,1 | .30492 | .30931 | .09497 | .04419 | .05141 |
| 0,7,1 | .30932 | .30931 | .30932 | .30931 | 0 |

Exact count probabilities were evaluated separately on each of the 256 archived initial training prompts before averaging uniformly. Number uses the adjusted policy.

| Task | P(positive M) + / 0 | $E r_M$ + / 0 | $E w$ + / 0 | Mean A−B conditional k3 coefficient |
|---|---:|---:|---:|---:|
| Sorting | .07324 / .01495 | .019724 / .000742 | .075849 / .075913 | .00003054 |
| Number | .03869 / .01566 | .008856 / .000966 | .115559 / .115620 | .00005384 |

The residual M reward coefficients are about 3.8% and 10.9% of the bonus values at startup. The small mean change in $w$ does not imply small pathwise changes. These are initial local coefficients, neither forecasts of cumulative credit nor fractions mediated.
