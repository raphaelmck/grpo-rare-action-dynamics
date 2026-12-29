# What delivered miss reinforcement can explain

21 December 2026 · Final theory addendum · [Practical specification](ESTIMATION.md) · [One-step definitions](CONVERSION.md) · [Existing endpoint certificate](CONVERSION_APPENDIX.md)

**Conclusion.** One extra update on each naturally occurring mixed-miss group suffices to measure the cumulative immediate effect on a fixed panel along the actual training path. The sum is unbiased for expected cumulative effective reinforcement under the parent training law. It can be paired with an exact signed remainder. Even perfect measurement of both does not identify the effect of removing miss reinforcement on subsequent establishment. A delayed optimizer effect can move the entire causal contrast into the remainder.

All mathematical claims below are [proof] unless marked [num] or described as recommendations. These are derivations for this measurement problem, without a priority claim. No new diagnostic outcomes or prospective predictions enter this addendum.

## 1. Two exact sums with different meanings [proof]

Use [CONVERSION §§1–2](CONVERSION.md) with one group of eight per update. Fix the evaluation panel, its weights and the function L. For the event use the mean of the 128 adjusted miss **probabilities**. The mean M/H log ratio is a separate readout. Write L_t for the value after update t, with all forward evaluation conventions fixed.

Let $\mathcal F_{t-1}$ contain the history through the previous update. Enlarge it to $\mathcal G_t$ by revealing the current scheduled prompt and any pre-draw controls. Thus $\mathcal F_{t-1}\subseteq\mathcal G_t\subseteq\mathcal F_t$. Include the parameters, optimizer moments and clock, reference, learning rate, preprocessing, mode, schedule information and past randomness. Condition at time zero on an entire exogenous prompt schedule if it leaves the stipulated draw laws intact. For an adaptive schedule reveal only decisions already made. For paired arms use the joint history and fresh shared uniforms with the right conditional marginals. The mathematical filtration leaves future innovations unrevealed, even when the implementation saves a replay seed.

Write $E_t$ for expectation given $\mathcal G_t$. Conditional on it the counts have multinomial weights $w_t(n)$ from the scheduled policy. Couple both branches on the same ordered samples and all common stochastic inputs. Integrate any remaining randomness, including order or stochastic forward choices. Count enumeration alone is exact only when the branch statistics are count functions, or after averaging over the other randomness. Assume integrability, and square integrability for variance statements.

Let $L_t^-$ be the one-step readout from the **parent pre-state** with only $r_M b_i$ removed from the ascent gradient before optimizer processing. Keep standardized flag reward, sampled k3 and all other inputs. This is a deletion of the M-versus-H reward contrast. Set

$$
 X_t=L_t-L_t^-,\quad Z_t=L_t^--L_{t-1},\qquad
 I_t=E_t X_t,\quad B_t=E_t Z_t,\quad
 A_n=\sum_{t\le n}I_t,\quad C_n=\sum_{t\le n}B_t .
$$

**Proposition 1.** The following hold simultaneously at all finite prefixes.

$$
 L_n-L_0=\sum_{t\le n} X_t+\sum_{t\le n} Z_t
         = A_n+C_n+M_n,\qquad
 M_n=\underbrace{\sum_{t\le n}(X_t-I_t)}_{U_n}
     +\underbrace{\sum_{t\le n}(Z_t-B_t)}_{V_n}.
$$

The first equality is literal accounting on a realized path. In the second, both U and V are martingales. Indeed each increment is centered given $\mathcal G_t$, hence also given $\mathcal F_{t-1}$. Add and subtract the deletion readout and telescope. No linearization of the optimizer or of L is used. Shared stochastic inputs make $X_t=0$ whenever $r_M=0$, including an all-M group. Thus only $1\le n_M\le7$ needs a fork. A changing panel would require an extra term for reindexing. For functions $L^{(t)}$, the sum of within-step changes differs from $L^{(n)}(w_n)-L^{(1)}(w_0)$ by $\sum_{t<n}(L^{(t)}-L^{(t+1)})(w_t)$.

**Unbiasedness.** Given the initial information, $E[\sum X_t\mid\mathcal F_0]=E[A_n\mid\mathcal F_0]$. The same holds unconditionally and for future sums given a prefix. More generally each summand may be multiplied by an integrable bounded $\mathcal G_t$-measurable weight, by conditioning each product. This includes sampling through a bounded stopping time τ, since $1\{t\le τ\}$ is already known at the start of t. It does not justify dropping the confirming step using its outcome, conditioning on eventual success, or choosing a window from future progress. Conditional on a complete deterministic replay, the natural sum is already fixed and generally differs from $A_n$. That random target integrates hypothetical draws at each parent state, without evolving the state under those draws. Neither $A_n$ nor $C_n$ is a trajectory of a separately trained model.

For matched arms, subtract the identities at every prefix. On any pair the signed difference in progress equals the difference of the two realized sums, or the difference of the two predictable sums plus $M_n^A-M_n^B$. Under joint conditioning the latter has incremental variance $v_A+v_B-2\,\mathrm{Cov}_t(\Delta L^A,\Delta L^B)$, where $v_a=\mathrm{Var}_t(\Delta L^a)$. The covariance depends on the sampling coupling. Two separate count histograms do not specify it.

## 2. Precision and cost [proof]

### Natural versus enumerated

Let $\pi_t=1-(1-m_t)^8-m_t^8$ for the scheduled training prompt, and let $\mu_t,\sigma_t^2$ be the conditional mean and variance of X on mixed-M groups. Set their weighted contributions to zero if $\pi_t=0$. The conditional law has an inactive atom at zero, so

$$
 I_t=\pi_t\mu_t,\qquad
 v_t^X=E_t(X_t-I_t)^2=\pi_t\sigma_t^2+\pi_t(1-\pi_t)\mu_t^2,
 \qquad E U_n^2=E\sum_{t\le n}v_t^X .
$$

The last equality follows by conditioning cross terms on the later pre-draw history. With the prompt revealed before each draw, the sum of these conditional variances is the predictable quadratic variation in the filtration with a zero-increment prompt-reveal substep. It is bounded by $\sum\pi_t d_t^2$ if $|X_t|\le d_t$ on active groups for predictable $d_t$. Also $E\sum X_t^2=E\sum(v_t^X+I_t^2)$. Observed squares alone are no deterministic variance cap. The variance of total progress noise uses $\mathrm{Var}_t(X_t+Z_t)$, including the cross term. Cancellation can be large.

Full conditional enumeration of all 45 counts (35 active) at every parent state recovers $A_n$ exactly under count sufficiency. It removes the error U **relative to this target**. For estimating the population mean, however,

$$
 \mathrm{Var}\!\left(\sum X_t\right)=\mathrm{Var}(A_n)+E\sum v_t^X+2\,\mathrm{Cov}(A_n,U_n).
$$

Future conditional means respond to earlier draws. For a two-step example take $X_1$ a fair bit and $X_2=Jd/.9$ with independent Bernoulli(.9) J and $d=1-X_1$ or $X_1$. Then $A_2=.5+d$ has variance 1/4 in both cases. The realized sum has variance $1/18$ or $1+1/18$, respectively, by conditioning on the bit. Rescaling both steps preserves the comparison. This is a generic adaptive sampling example. No universal ordering of seed-level precision follows from the path error calculation.

### Predictable controls and exact nonlinear residuals

Choose a function $h_t$ of the current group **before** drawing it, with known conditional mean $\bar h_t$. Use the same function for the realized group. Then

$$
 \widehat A_n(h)=\sum_{t\le n}[\bar h_t+X_t-h_t(n_t)],\qquad
 E(\widehat A_n(h)-A_n)^2=E\sum_{t\le n}\mathrm{Var}_t(X_t-h_t).
$$

This follows by the same centering argument. The conditional improvement is $2\,\mathrm{Cov}_t(X_t,h_t)-\mathrm{Var}_t(h_t)$, which can be negative. A corrected sum plus the original realized remainder no longer telescopes. Keep both versions.

* A cheap choice is $h_t=c_t r_M$, with $\bar h_t=c_t W_t$ from the scalar weights. The locally optimal coefficient for this error is $\mathrm{Cov}_t(X_t,r_M)/\mathrm{Var}_t(r_M)$ when the variance is positive, by completing the square. A lagged secant from the preceding trigger is predictable and need not be optimal. Using the current secant to correct its own draw generally introduces bias.
* For a smooth panel take $h_t(n)=\nabla L(w)^\top(u(n)-u^-(n))$ with the two **actual proposed parameter displacements**, each including its adaptive denominator. If the panel gradient is K-Lipschitz on the convex hull of the pre-state and both post-states, integration along the segment between post-states gives
$$
 |X_t-h_t|\le \tfrac K2(\|u\|+\|u^-\|)\,\|u-u^-\|.
$$
Indeed the distance of the interpolated displacement from zero is at most the interpolation of its endpoint norms. The conditional variance is bounded by the conditional second moment of this right side. Smoothness helps explain a small residual. Unbiasedness needs only consistent control evaluation and integration, even with quantization. A projection without its residual can be biased.

### Random times

Condition on the entire unmodified parent path. For independent simple random samples without replacement of $k_s$ times from strata of size $N_s$, let $D(f)=\sum_s N_s\overline f_{\text{sample},s}$. Then

$$
 E_{\rm design} D(f)=\sum_t f_t,\qquad
 {\cal V}(f)=\mathrm{Var}_{\rm design} D(f)=
 \sum_s N_s^2(1-k_s/N_s)S_{f,s}^2/k_s ,
$$

with finite population variance using divisor $N_s-1$ and zero variance for a census. Each inclusion indicator has mean $k_s/N_s$ and distinct pairs have joint mean $k_s(k_s-1)/(N_s(N_s-1))$, giving both formulas by expansion. For shared slots across arms apply this to their difference. Independent unbiased inner estimates with variances $q_t$ add $\sum_s(N_s/k_s)\sum_{t\in s}q_t$ by conditioning on the selected indices. For a residual stratum of mass u sampled with replacement r times, $q_t=u^2\mathrm{Var}_{\rm stratum}(X-h)/r$. One time per stratum gives no internal estimate of its time variance.

| Estimator | Conditional design mean given parent | Mean squared error to $A_n$ over parents and design |
|---|---|---|
| All natural forks | $\sum X_t$ | $E\sum v_t^X$ |
| Exact enumeration at random times $D(I)$ | $A_n$ | $E{\cal V}(I)$ |
| Natural effects only at random times $D(X)$ | $\sum X_t$ | $E[\sum v_t^X+{\cal V}(X)]$ |
| $D(\bar h)+\sum(X_t-h_t)$ | $\widehat A_n(h)$ | $E[{\cal V}(\bar h)+\sum\mathrm{Var}_t(X_t-h_t)]$ |

The design error is centered given the untouched path, so the cross term vanishes. The last row needs h at every actual trigger if zero elsewhere, even though its mean is enumerated sparsely. By contrast, sampling the nonlinear residual independently **at the selected times** gives a design-unbiased estimate of $A_n$ with the inner variance above. For Bernoulli thinning of triggers with independent inclusion probability $a_t$ given the path, the conditional mean of each retained $X_t/a_t$ including its inclusion indicator is $X_t$, and its variance is $(1-a_t)X_t^2/a_t$. The retained $(1-a_t)X_t^2/a_t^2$ estimates this variance without bias.

## 3. Finite budgets and the information needed for a bound [proof]

For the fixed panel use $L_t=128^{-1}\sum_j m_{jt}$ and define $H_N(v)$ as the indicator of **some** window of 20 consecutive post-update values all at least .10 by N. Applying a logistic function to mean M/H log odds changes the estimand. Even constant $y=\log(m/h)=\log(.2)$ gives $m=.2/(1.2+f/h)$, above .10 at $f/h=.1$ and below it at $f/h=2$. Neither an endpoint total nor one isolated high value ensures a streak.

Let $P_n=L_0+A_n+C_n$. The relevant noise is $\xi_t=\Delta L_t-I_t-B_t$. The same construction below also bounds estimation error by substituting $X_t-I_t$ or the centered nonlinear residual. For prechosen positive slopes λ define

$$
 c_t(\lambda)=\log\max_{\pm} E_t\exp(\pm\lambda\xi_t),\qquad
 b_n=\min_{\lambda\in\Lambda}
 \frac{\log(4|\Lambda|/\delta)+\sum_{t\le n}c_t(\lambda)}{\lambda}.
$$

Use any predictable upper bounds for c. For each sign and slope the exponential of the signed scaled partial noise minus the accumulated c is a nonnegative supermartingale starting at one, by direct conditioning. Stopping when it first reaches $4|\Lambda|/\delta$ or at N bounds the crossing probability by $\delta/(4|\Lambda|)$. Union over signs, slopes and both arms gives simultaneous $P_n-b_n\le L_n\le P_n+b_n$ for all prefixes with probability at least $1-\delta$. This allows adaptive stopping, without selecting an uncharged slope after seeing the path.

Write $H_a^\pm=H_N(P^a\pm b^a)$, with the width at **each** step. Monotonicity of the window test bounds each observed event between these indicators on its coverage event. Each arm fails coverage with probability at most $\delta/2$. Taking expectations separately and subtracting gives

$$
 E[H_A^- - H_B^+]-\delta
 \ \le\ \Pr_A(\tau\le N)-\Pr_B(\tau\le N)\
 \le\ E[H_A^+ - H_B^-]+\delta .
$$

This suffices for an incidence ordering only if the interval excludes zero. A signed advantage in $A_n$ can be canceled by $C_n$, or arrive too late. These expectations are over the entire parent histories. The width is evaluated on those histories too. A finite sample of the indicators still has between-seed uncertainty. If all paths are logged, scoring their actual streaks directly is simpler.

**Available information.** Full conditional enumeration gives c when the count law suffices. With $v_t=E_t\xi_t^2$ and predictable $|\xi_t|\le d_t$, a cheaper upper bound is $v_t(e^{\lambda d_t}-1-\lambda d_t)/d_t^2$, interpreted by continuity at zero. Expand the exponential, use $E_t|\xi_t|^k\le v_td_t^{k-2}$ for $k\ge2$, then $\log(1+x)\le x$. This charges predictable quadratic variation at small slopes. It needs a valid tail envelope. Estimated variances at a handful of checkpoints do not supply one.

One can also use observed squares for a **fixed** slope with $\lambda d_t\le1/2$. For $x\ge-1/2$, $\log(1+x)\ge x-x^2$ by differentiation. Thus $\exp(\pm\lambda\xi_t-\lambda^2\xi_t^2)\le1\pm\lambda\xi_t$ and the same stopping proof applies with $\sum c_t$ replaced by $\lambda^2\sum\xi_t^2$. For estimation error one can avoid the unknown centering in the squares. Take $R_t=X_t-h_t$, $|\lambda R_t|\le1/2$. Then
$$
 E_t\exp\{\pm\lambda(R_t-E_t R_t)-\lambda^2 R_t^2\}
 \le e^{\mp\lambda E_t R_t}(1\pm\lambda E_t R_t)\le1 .
$$
This gives observable squared residuals for the dense control or natural estimator. It still needs a reliable bound on all possible residuals. A rare unseen large response matters.

**Practical limit.** With only $L_t\in[0,1]$, the existing range proof at 95% simultaneous coverage for two arms gives half-width $\sqrt{N\log(80)/2}$, about 36.26 at 600 and 72.52 at 2,400. Even resolving a .095 margin by this constant-range argument would require per-step range below .00262 or .00131 respectively. With only $|X_t|\le1$ the observed-square construction for natural forks has penalty at least $2\log(80)>8.7$ before adding any squares. Such bounds cannot resolve small early effects. Substituting an observed maximum, ignoring randomness of time sampling, or applying the band to $\sum X_t$ as though it were total drift would be invalid. We stop at this check for the neural application.

## 4. Reproducible scale check [num]

Run from this directory with a C++17 compiler and the project Python environment.

    ../../.venv/bin/python -B cumulative_check.py

[Runner and independent finite checks](cumulative_check.py) · [Parent simulator](cumulative_mc.cpp) · [Recorded output](cumulative_check.txt). The runner compiles in a temporary directory. It checks all $3^8$ ordered draws against count probabilities and moments at ten policies, the two-step variance reversal, time sampling and the delayed-effect example below. The simulator checks path closure after each update.

Synthetic single softmax with three free logits and an identical panel readout. Start at $(.92693,.06807,.005)$, κ=.1, with reference equal to the start in A and .9 of initial flag mass **redistributed to H** in B. Both retain all sampled KL terms. Use the group rule in [CONVERSION §1](CONVERSION.md), SGD step .08 or Adam step .005 with (.9,.999), offset $10^{-8}$ and zero decay. There are 192 matched blocks per optimizer, seeds 991010 through 991201, common role uniforms within a pair and a separate time stream. The choices stress early rarity and later crossings. They are not fits to either neural task.

**Error to the on-path conditional sum.** The following are square roots of mean computed error variances from §2, in panel probability units, for A. The last two columns use one uniform time per 100 updates. The sparse hybrid uses the last row of the §2 table. The dense projection uses both actual optimizer steps, with the exact forward residual on natural triggers.

| Optimizer, horizon | Mean triggers | Mean $A_n$ | Natural | Lagged secant | Dense projection | Random-time exact | Sparse hybrid |
|---|---:|---:|---:|---:|---:|---:|---:|
| SGD 600 | 13.4 | .001842 | .000521 | .000184 | .0000132 | .000115 | .000114 |
| Adam 600 | 18.8 | .000250 | .0000600 | .0000225 | .000000134 | .0000211 | .0000211 |
| SGD 2,400 | 253.6 | 1.0331 | .03915 | .001119 | .000742 | .46843 | .46899 |
| Adam 2,400 | 470.9 | .11938 | .002705 | .0000655 | .0000224 | .01897 | .01893 |

Signed cumulative contributions can exceed one because the remainder offsets them. Empirical RMSEs, paired SEs and B results are in the output. At 600, exact random-time enumeration beat natural sampling for path accuracy. At 2,400, large within-stratum variation reversed the ranking. The lagged control helped in this homogeneous model. The sparse projection inherited the time variance. These comparisons do not equalize computation. Small path error need not improve population precision much. For SGD at 2,400 the paired SE was .04123 for exact dense enumeration and .04154 for natural forks despite very different path errors.

**Streaks.** Use $\Lambda=\{32,128,512,2048\}$ and $\delta=.05$ per matched pair. Compare exact conditional exponential moments against the same slope grid with the conditional range bound $\lambda^2(\mathrm{range}_t)^2/8$ from [CONVERSION_APPENDIX §C](CONVERSION_APPENDIX.md). Both need all-step information here. At 600 every observed count and both pairs of bounds were zero. At 2,400 the counts out of 192 were

| Optimizer and arm | Observed | Lower to upper, exact moments | Lower to upper, range |
|---|---:|---:|---:|
| SGD A | 139 | 139–139 | 139–151 |
| SGD B | 66 | 65–68 | 62–73 |
| Adam A | 191 | 191–191 | 191–191 |
| Adam B | 174 | 174–175 | 174–175 |

The paired empirical lower and upper differences before coverage adjustment were 71–74 and 16–17 counts respectively. These are descriptive checks of the path indicators, not confidence intervals for population effects. One Adam A trajectory left its exact-moment band at some prefix. No SGD path did. The width can be substantial and still resolve a streak far from the boundary. The gain over a range bound was model dependent. This demonstration gives no calibration for sparse neural probes.

## 5. Why one-step identification stops short of establishment [proof]

**Immediate intervention.** Given the pre-state and common exogenous inputs, X is the causal effect on the next readout of retaining the specified contrast. That effect is relative to H and depends on the chosen deletion. The optimizer states after the two updates can differ even when X vanishes.

**Parent accounting.** The realized sum and its expectation in §1 repeatedly reset the comparison to each parent pre-state. The remainder Z retains historical miss effects, standardized flag interactions, KL, decay and optimizer carryover. Its sign is unrestricted. Assigning a fraction of the arm effect to the miss pathway by dividing these sums is unjustified.

**Training-policy intervention.** Let P retain the reward and D delete that contrast at every step while sampling from its own current policy. Include history, optimizer, streak length and an absorbing confirmation flag in the state. Let $V_t^D(s)$ be the probability of confirmation by N from the post-t state s under subsequent D updates. Let $S_t,S_t^-$ be both post-states from the same P pre-state and innovations, updating the streak separately. Starting from the same law,

$$
 \Pr_P(\tau\le N)-\Pr_D(\tau\le N)
 = E_P\sum_{t=1}^N [V_t^D(S_t)-V_t^D(S_t^-)] .
$$

Indeed $E_P[V_t^D(S_t^-)\mid\mathcal F_{t-1}]=V_{t-1}^D(S_{t-1})$ by one D transition at the common state, integrating the scheduled prompt if needed. Use full histories or the same transition rules on all reachable states, including hybrid histories. Telescope in expectation, using the terminal confirmation flag and the initial D value. Only active groups contribute, but each term requires **continuation values** for two states. The one-step panel contrast omits them. The formula is for a fixed budget. An eventual comparison would require a limit of the event probabilities or further follow-up.

**Counterexample with actual Adam carryover.** Use one trainable scalar θ starting at zero. On the first scheduled prompt keep F/H fixed and let the M/H log ratio increase with unit slope in θ, starting at $(.927,.068,.005)$ with matching reference. Thus sampled KL is zero at this step and the ascent gradient is $r_M$ or zero after deletion. All subsequent prompts have constant logits with explicit zero gradients, so the optimizer still steps. Use Adam as in §4 with unit learning rate. Give each held-out prompt the same miss probability
$$
 m(\theta)=\operatorname{sigmoid}\!\left(\operatorname{logit}(.005)+8\max(0,\theta-1.2)\right)
$$
and split remaining mass at a fixed positive F/H ratio. This is a three-action softmax. Both first-step values are .005 since $\theta_1\le1$. All subsequent immediate contrasts are zero because the input directions vanish.

**Arithmetic corrected 22 December 2026.** On every active first group $g=r_M>.09$ by the finite count formula. The first two displacements are $g/(g+\epsilon)$ and $(.9/1.9)g/(g\sqrt{.999/1.999}+\epsilon)$, giving $\theta_2>1.66$. The threshold requires only $1.2+[\operatorname{logit}(.1)-\operatorname{logit}(.005)]/8<1.59$. Later displacements remain nonnegative. Thus steps 2 through 21 confirm exactly when the first group was mixed-M. D stays at the initial probability. **Every $X_t$ and $I_t$ vanishes, yet the incidence contrast is $1-.995^8-.005^8\approx.039307$.** All observed gain is assigned to Z. This is an existence example, without a claim that the neural tasks have this form.

**Nonidentification even with all parent forks.** The preceding example rules out equating the two sums. A separate pair of models rules out recovering the intervention effect from the observed scores alone. Start two log-ratio offsets $(u,v)$ at zero on the same first prompt with the same initial p and q as above. They add to F/H and M/H log ratios respectively. Use momentum ascent from zero velocity, unit step, momentum .9. Later prompts have explicit zero gradients. Freeze the learning rate after step 2. For first group n the initial full and deletion offsets are
$$
 d(n)=(r_F,r_M),\qquad e(n)=(r_F,0).
$$
At step 2 the parent reaches $1.9d(n)$ and stays there. Deleting on that parent step changes nothing. Sustained deletion instead reaches $1.9e(n)$ and stays there. Set $c=1.9e(6,1,1)$ and let every evaluation prompt have fixed positive F/H ratio. In world one use constant miss probability .005. In world two use
$$
 .005+.195\left(1-\| (u,v)-c\|^2/.001^2\right)_+^2.
$$
Both are fixed softmax readouts by splitting the remaining mass in the stipulated ratio. The support of the extra term misses the origin and every $d(n), e(n), 1.9d(n)$, but contains $1.9e(6,1,1)$ and no other $1.9e(n)$. This is a finite check by substitution of the 45 count triples. In detail, $c_1\in(-.57935,-.57933)$, the distance to every first offset exceeds .11 and to every second parent offset exceeds .008. The nearest other scaled deletion offset is more than .0017 away. The [CPU check](cumulative_check.py) verifies the separations against the support radius.

Thus all natural parent scores, all one-step deletion scores at parent states, their panel gradients and the entire training sample law agree. Even both realized sums are identically zero. The P-minus-D incidence contrast at 21 is zero in world one and $-56(.927)^6(.068)(.005)\approx-.01208$ in world two, since only the specified first group gives D twenty high values. This construction concerns identification from these measurements. Access to the model evaluated on the new continuation states supplies additional information.

**Early prediction.** Two training rules can coincide through a landmark and then freeze or continue. For example, after step 1 in the Adam example, freezing the learning rate prevents every crossing while leaving all prefix observations unchanged. Early scores require out-of-sample validation with a fixed landmark, risk set, horizon and independent blocks. Calibration for future events would be a predictive result. The observed decomposition alone cannot furnish it.

**One future intervention, if needed.** Precommit an independent behavior run's ordered prompt and group tape. From identical starting states replay it in two branches, retaining versus deleting the contrast throughout. Hold reference, exposure counts, timing, compositions and external randomness fixed. Recompute the model scores, KL terms and optimizer evolution at each branch's own state. Compare paired streaks and probability paths over independent tapes, including tapes with no triggers. This directly tests the controlled cumulative effect under fixed realized opportunities. It changes the training law to forced replay. Expected on-policy exposure need not agree, and policy-dependent future sampling is excluded. To measure the full on-policy effect instead, both continuations would have to sample from their respective policies.

## 6. Manuscript recommendation

**Freeze the mathematical scope.** Add Proposition 1 in a short paragraph after the one-step identity, with the natural trigger rule and the warning about historical carryover. If the forks are collected, report the two signed sums alongside the observed streak and absolute local and transfer probes. Retain the existing timing theorem and historical forecast record as in [HANDOFF](HANDOFF.md).

Put the variance identity, the conditional versus realized distinction and the delayed Adam example in the appendix if space allows. Reserve the two-world construction for an explicit nonidentification claim. Use the continuation identity to explain the causal limit. Leave the generic concentration refinements, simulation rankings and untested replay proposal out of the main paper. The most informative near-term measurement is the unthinned early parent fork paired with the independent conditional probes. A long-run causal claim would require a different experiment.
