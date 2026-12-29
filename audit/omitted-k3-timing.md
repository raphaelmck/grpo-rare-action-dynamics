# What happens when the competitor’s sampled k3 term is removed?

**Working derivation for independent review · December 20, 2026.** This note extends the setting of [the timing theory, §§1–3](../research/grpo-timing-theory/THEORY.md) to the mask used in the [on-policy experiment](narval-onpolicy.md). The results below concern one prompt with fixed affine geometry. No priority claim is made. A separate audit of this argument is still needed. Neither the theorem nor the numerical values apply directly to LoRA AdamW.

## Proposed result [proof, draft]

Retain the three rewards, group of eight, sample SD plus 0.0001, initial policy and reference $q=(a,b,\rho)$, $0<b\le .15$ fixed, $0\le\kappa\le .1$. Use ascent with a fixed positive definite contrast Gram matrix with entries $A,B,C$ as in the theory note, $0<B<\min(A,C)$. Put

$$
\lambda=B/A,\qquad D=C-B^2/A,\qquad
\gamma=(1-\lambda)^{-1},\qquad r=\kappa\rho,\qquad
T_0=\rho^{-\gamma},\qquad H=rT_0.
$$

Zero only the sampled k3 penalties on action $F$ (the competitor), keeping the original denominator. For deterministic expected-gradient flow, the time to $m=.10$ has order

$$
L_{\rm omit}= T_0\,\frac{\log(1+H)}{H},
$$

with ratio interpreted as one at $H=0$. For sampled SGD with constant step $\eta$ within each run, the same two-sided order holds with probability tending to one for $\eta$ times the first 20-step confirmation time, provided

$$
 \eta\,[\log(1/\rho)+H^{1-\lambda}]\longrightarrow0.
$$

When $H\to\infty$, the stronger estimate for either clock $T$ is
$$
 rT=\frac{1-\lambda}{D}\log H+O(1)
$$
with the bounded error holding with probability tending to one in the sampled case. The limit is $\rho\to0$ with $b$ and geometry fixed. The sufficient step-size condition here is stronger than the one in the unmasked study.

For independent logits $(A,B,C)=(2,1,2)$, $H=\kappa/\rho$. Thus omission crosses over at $\kappa$ of order $\rho$, compared with order $\rho^2$ for full k3 in the original analysis. For $\kappa/\rho\to\infty$, the leading term is $\log(\kappa/\rho)/(3\kappa\rho)$. The additive error in $rT$ can be large compared with the leading term at experimentally accessible rarity.

## Derivation

### 1. The drift changes in two coordinates

Let $p=(h,f,m)$ and let $\alpha,\beta$ denote minus the mean advantage conditional on drawing $F$, and the mean advantage conditional on drawing $M$, respectively, for one designated draw. The expected sampled penalty with all terms is $\kappa(q-p)$ [lit, Tang and Munos, 2506.09477v1, Eqs. 3–4, as recorded in the project map (external record)]. The omitted contribution is exactly $\kappa(b-f)(e_F-p)$ by conditioning on that draw. Therefore for the masked total logit ascent vector $g$,

$$
 u=-E[g_F\mid p]= f[\alpha-\kappa(b-f)],\qquad
 v= E[g_M\mid p]= r+m[\beta-\kappa+\kappa(b-f)].
$$

The competitor loses its additive restoration. The miss retains $r$. This differs from setting the reference probability of $F$ to zero and redistributing its mass.

Use $x=\log(f/h)$ and $y=\log(m/h)$. Let $U,V$ accumulate actual $-g_F,g_M$ in learning-rate units, and $\bar U,\bar V$ their predictable counterparts with slopes $u,v$. For flow the two coincide. Then $x=x_0-AU+BV$ and $y=y_0-BU+CV$ exactly.

Work up to the first hit of .10 or .12, bounding using the larger cutoff. While $x\le0$, $h\ge.44$ and $f\le.5$. The group bounds in §3 of the timing theory give $\alpha\ge 1.7(7/8)(1-f)/(\sqrt{8/7}+.0001)$ and $\beta\ge .3(7/8)(1-m)/(\sqrt{8/7}+.0001)$. Both are at most $7/\sqrt8$. Hence $u\asymp f$, $v-r\asymp m$, and $-Au+Bv$ is strictly negative for $-.05\le x\le0$ and small $\rho$ (there $f\ge.428$, $u>.33$, $v<.30$). The strip keeps flow below zero. For sampled dynamics it does so up to the small martingale error treated in §3 below.

### 2. A scalar comparison

Linearly interpolate the predictable sums on steps, holding their slopes fixed at the pre-step values. Work while the two cumulative martingale errors are bounded by a sufficiently small fixed constant. For flow use zero errors. At time $t$, put $Z=\exp(A\bar U)$ and $W=\bar V-rt$. The odds identities and bounded $h$ imply

$$
 Z'\asymp e^{B\bar V},\qquad
 W'\asymp \rho Z^{-\lambda} e^{C\bar V}.
$$

On a sampled step these estimates hold throughout the step because the predictable slopes are bounded, and use the pre-step $h$ and errors only. All comparison constants are independent of $\rho,\kappa,\eta$. Write $J(t)=1+\min(t,1/r)$ with $1/0=\infty$. Since $\bar V'\ge r$, integration gives

$$
 cJ(t)e^{Brt}\le Z(t)\le KJ(t)e^{B\bar V(t)} .
$$

For the lower bound integrate $e^{Brs}$, and for the upper use $\bar V(s)\le\bar V(t)-r(t-s)$. In particular, with $w(t)=\rho J(t)^{-\lambda}e^{Drt}$,

$$
 c w(t)e^{DW(t)}\le W'(t)\le K w(t)e^{CW(t)}.
$$

Let $I(t)=\int_0^t w(s)\,ds$. Integrating the left inequality against $e^{-DW}$ shows that $I(t)$ cannot exceed a fixed constant while still below threshold. Integrating the right one against $e^{-CW}$ keeps $W$ bounded while $I(t)$ is smaller than a sufficiently small positive constant. During that interval $m\le K w(t)$ at grid points where errors remain bounded, by the odds identity. Uniformly up to any fixed upper bound on $I$, $w(t)=o(1)$. Before $1/r$ it is at most $e^D\rho$, and afterwards $w(t)=w(1/r)+Dr[I(t)-I(1/r)]$. Thus the first threshold hit must occur between two constant levels of $I$. A final sampled step changes $I$ by $o(1)$ on such intervals.

For $1\ll t\le1/r$, $I(t)\asymp \rho t^{1-\lambda}$. If $H\to0$, fixed positive levels occur on scale $T_0$. For $H$ bounded above and away from zero they occur on scale $1/r\asymp T_0$. If $H\to\infty$, $I(1/r)\asymp H^{-(1-\lambda)}\to0$, and for $t\ge1/r$,

$$
 I(t)-I(1/r)=\frac{\rho(1+1/r)^{-\lambda}}{Dr}
                   \left(e^{Drt}-e^D\right).
$$

Solving at any fixed positive level gives $Drt=(1-\lambda)\log H+O(1)$. These regimes yield the displayed order, including for parameters that move among regimes by subsequences.

### 3. Why the small-step condition matters

For the sampled argument stop at the first upper threshold, $x\ge0$, either cumulative martingale error reaching $\delta>0$, or a deterministic horizon $K_0 T_0$ (round up one step). Choose $\delta$ so that $2(A+B)\delta<.02$. Use all steps starting before this stop, including the step causing exit. On any earlier grid point the lower bound in §2 gives $m\ge c w(t)$ since $W\ge0$. More precisely $m\ge c w(t)e^{DW(t)}$. Since $J\le1+K_0 T_0+1$ and $m\le1$, this implies $W=O(\log(1/\rho))$. Also $I=O(1)$ by the left comparison, implying $rt=O(\log(1/\rho))$ by the explicit tail integral (or $rt\le1$). The upper bound for $Z$ now gives $\bar U=O(\log(1/\rho))$. The bounds for both predictable sums extend over the exit step by bounded slopes. Consequently the pre-step sums of $\eta(f+m+r)$ are $O(\log(1/\rho))$.

For one group,
$$
 E[g_F^2+g_M^2\mid p]\le K(f+m+r^2/m).
$$
Indeed the centered reward component is zero for actions absent from the group and bounded for present ones. The enabled $H$ penalty coefficient is bounded since $h\ge.44$, and its two score coordinates are $-f,-m$. The enabled $M$ coefficient is bounded by $K(1+r/m)$ on an event of probability at most $8m$. There is no enabled $F$ term. This proves the claim without independence between reward and KL noise. For $r>0$,

$$
 \sum_{n<{\rm stop}}\eta\,r^2/m_n
 \le K\frac{r^2}{\rho}\sum_{n\ge0}\eta(1+n\eta)^\lambda e^{-Drn\eta}
 \le K'\frac{r^{1-\lambda}}{\rho}=K'H^{1-\lambda},
$$

using the lower bound on $m$ and an integral comparison for $\eta\le1$. The sum is zero at $r=0$. Thus the total predictable quadratic variation of both stopped errors is at most $K\eta[\log(1/\rho)+H^{1-\lambda}]$. The squared martingale maximal inequality makes their suprema $o_P(1)$, including the exit step. On this event the strip in §1 cannot be crossed: the deterministic component per step is $O(\eta)$ and points down throughout the strip, and the noise difference between any two steps tends uniformly to zero. Nor can a step jump directly from a vanishing $m$ to the threshold. This closes the stopping argument. Choose $K_0$ large enough to exceed the upper comparison time, possible since $w(t)\ge\rho(1+t)^{-\lambda}$.

Apply the lower bound to .10 and the upper bound to .12. On reaching .12, $h$ remains bounded away from zero because the last logit changes are $o_P(1)$. Both enabled ratios stay bounded over the next 19 steps by induction, so these evaluations remain above .10 for sufficiently small $\eta$. The 19-step cost changes neither asymptotic statement.

### 4. A contrasting lower bound when steps are larger [proof, draft]

For $1\le t=\eta N\le T_0$ and $0<\eta\le\eta_0$ sufficiently small, the masked process satisfies
$$
 \Pr(\text{any }M\text{ sampled or }m\ge .10\text{ reached by }N)
 \le K\rho t^{1-\lambda}/\eta.
$$
In particular, when $H\to\infty$ and $\eta(H/\log H)^{1-\lambda}\to\infty$, the probability of even a first miss on any constant multiple of the deterministic omission clock vanishes. This includes a fixed sufficiently small step for fixed positive $\kappa$. This is only a lower bound on the sampled clock in that regime.

**Argument.** Couple to a process drawing all eight answers from the current $H,F$ distribution renormalized by $1-m$ at each step. At each group first toss a coin with success probability $1-(1-m)^8\le8m$ to decide whether the real group contains any $M$. Until the first success the real path uses the two-answer draws. Continue the auxiliary process regardless of coin outcomes. This is a sequential coupling, so it does not assume independence conditional on future survival.

Stop the auxiliary process at $V\ge1$, $m\ge.10$ or $x\ge0$. Before exit, $h\ge.45$, and $X=e^x\le1$ satisfies $f\asymp X$, $m\le K\rho X^\lambda$ by the odds identity. Only the $H$ penalty is active in the auxiliary group. Its coefficient is bounded, so $|\delta V|\le K\eta m$. Near $x=0$ the $H$ coefficient is nonnegative since $h<a$. Both $g_F,g_M$ are then nonpositive for every group, so $x$ cannot cross zero for small steps. Elsewhere increments are bounded by $K\eta$. Even on the exit step $V\le1+K\eta$ and the odds identity rules out a hit of .10 for small $\rho$.

For the binary reward draws, with $s=f/(1-m)\le1/2$, the expected negative reward component on $F$ is at least $s(1-s)(7/8)1.7/(\sqrt{8/7}+.0001)$. The penalty can reduce this by at most $\kappa f$. Thus the conditional mean of $-g_F$ is at least $cf$. Its second moment is $O(f)$ because the reward component requires an $F$ draw and the enabled penalty contributes $O(f)$ to that coordinate. Taylor expansion yields
$$
 E[\delta X\mid p]\le\eta X(-cX+K\rho X^\lambda)
 \le\eta X(-c'X+K'\rho^\gamma)
$$
after absorbing the second-order term $K\eta^2X(f+m^2)$. Kill $X$ to zero at exit. Jensen's inequality gives $z_{n+1}\le z_n[1+\eta(K'\rho^\gamma-c'z_n)]$ for its expectation, hence $z_n\le K[(1+n\eta)^{-1}+\rho^\gamma]$. Indeed above $2K'\rho^\gamma/c'$ the reciprocal grows by at least $c'\eta/2$ per step, and the lower interval is invariant since the quadratic upper bound is increasing there.

By concavity and $t\le T_0$, the expected stopped sum of $\eta m$ is at most $K\rho t^{1-\lambda}$. This bounds the probability of reaching $V=1$ by total variation, while the union bound on coin successes costs at most $8/\eta$ times the same sum. Together these imply the display.

## What to audit next

1. Check the stopped quadratic-variation argument and uniformity over $H$. The singularity now belongs to the miss coefficient, even though the competitor's term is off.
2. Close the logarithmic gap between the step-size conditions in §§3 and 4. Investigate a matching upper bound after the first sampled miss. A large positive jump may shorten the remaining wait.
3. Keep the [anchor perturbation](../research/grpo-timing-theory/PREDICTIONS.md) distinct. The numerical reference-change thresholds are still untested. For LoRA AdamW, the forecasted one-step comparisons and the proposed frozen-denominator control target quantities the tabular theorem cannot settle.

## Numerical check [num]

The [independent flow script](code/omitted_k3_flow.py) computes expected reward gradients using the 45 multinomial count vectors, checks both expected penalties against all 6,561 ordered groups at 12 probability pairs and integrates in cumulative activity time. The maximum absolute gradient discrepancy was about 1.0 × 10⁻¹⁴. The [raw output](results/omitted_k3_flow.txt) includes three geometries and initial miss probabilities down to 10⁻¹¹. This checks the drift and numerical examples, not the stochastic proof.

| Initial miss probability | Zero KL | Omit competitor | Full k3 |
|---|---:|---:|---:|
| 0.005 | 222.11 | 210.03 | 165.28 |
| 0.0025 | 781.14 | 680.32 | 399.49 |
| 0.00125 | 2,923.73 | 2,211.93 | 889.41 |
| 0.000625 | 11,314.56 | 6,894.62 | 1,885.39 |

First mean-flow hits of 0.10 in learning-rate units for independent logits, b = 0.06807 and active κ = 0.1. These are neither sampled confirmation times nor Qwen training steps. At λ = 1/2, κ = 0.1, the centered residual in the sharp estimate is −1.128, −1.108 and −1.104 at ρ = 10⁻⁷, 10⁻⁹ and 10⁻¹¹. The residual illustrates the importance of finite-rarity constants.
