# Proofs for the zero-penalty results

All claims here are [proof]. Symbols are local to the corresponding sections of [CORE](CORE.md). Use natural logarithms. Constants may change from line to line. A stopped sum always includes the jump that triggers stopping. All optional estimates can first be applied up to a deterministic integer and then extended by monotone convergence or Fatou.

## 1. Two comparisons for the stochastic clock

Let $a=1-b-\rho$. Throughout,
$$
 f/m=(b/\rho)e^{H(U)-U+R-W},\qquad m/h=(\rho/a)e^{-H(U)+W}.
$$
Extend F to negative arguments by the same oriented integral. Its derivative has Lipschitz logarithm, so
$$
 |\Delta F-F'(U)\Delta U|\le K F'(U)(\Delta U)^2.
$$
This follows by integrating the ratio of derivatives along a bounded jump. In the nonnegative case the change is directly comparable to $F'(U)\Delta U$.

For signed increments stop additionally on either coordinate below −L. For $X=U,V$, Taylor's inequality implies $E[e^{-s\Delta X/\eta}\mid\mathcal F]\le1$ for small fixed $s>0$ since the linear term dominates the quadratic by the drift and moment hypotheses. Thus this exit costs at most $2e^{-sL/\eta}$ by maximal inequality. For nonnegative increments use L=0 and no such exit. In estimates below $K_L$ includes bounded overshoots. Take L large after the rarity limit, or fixed positive L for vanishing steps. Put $Z=e^{-dV}$. Conditional on a live state,
$$
 E\Delta Z\le-c\eta m Z,\qquad
 E\Delta(\rho F(U))\le K_L\eta m Z . \tag{1}
$$
The first follows by Taylor for small signed steps and by a positive lower bound on $(1-e^{-dz})/z$ over bounded positive z otherwise. For the second, multiply the drift and second moment bound by $\rho F'(U)$ and use the exact f/m identity and $R-W\le K_L-dV$. Thus from any live state the expected remaining sum of $\eta m Z$ to any stop is at most $K Z_{\rm start}$, and the expected increase in $\rho F$ is at most $K_L Z_{\rm start}$. No monotonicity of the sample counts has been used.

**Early bound.** Stop also at $V\ge1$ or $U\ge u$ for $u\ge1$. While live, $1-f$ is bounded below since $U\ge-L$ and R is bounded. Now $E\Delta(\rho F(U))\ge c_L\eta m$ by the lower drift and the bounded comparison of R,W. Also $E\Delta e^U\le K_L\eta$ since $e^U f$ is bounded. At the stopped time $E V\le K_L\rho(1+F(u+K\eta))$ by summing drift bounds. With signed V, its negative part has expectation at most $K\eta$ by the exponential bound. To remove this error at **fixed** step, use instead $\psi(V)=e^V-1-V\ge0$. Up to this stop its drift is at most $K_L\eta m$ by Taylor, so the same bound holds for $E\psi(V)$. On reaching 1 this function is bounded below by a positive constant. A hit before these exits is impossible for small rarity since $y\le\log(\rho/a)+K_L$ even at such a hit with bounded V. If bounds are imposed only before hitting, use the bounded logit changes stated in CORE. Therefore, apart from the lower exits,
$$
 \Pr(T\le t)\le K_L[(1+t)e^{-u}+\rho(1+F(u+K\eta))]. \tag{2}
$$
Use $u=\log(1+t)+J$ with J large fixed. The Lipschitz logarithm implies $1+F(z+J)\le K_J(1+F(z))$ for $z\ge0$ by integrating over the preceding unit interval. Take J large after the rarity limit. For finite $F(\infty)$ take u to infinity for each finite t, then t to infinity.

**Late bound.** Until $U\ge u$ or hitting or lower exit,
$$
 mZ\ge c_L\rho e^{-H(u)}.
$$
Indeed $h+f=1-m$ is bounded below. If h is large use m/h, otherwise use m/f and $U\ge-L$. Thus (1) bounds the expected duration of this stopped experiment by $K_L e^{H(u)}/\rho$. The chance of the upper U exit is bounded by $(K_L+O_L(\rho))/(\rho F(u))$ since F is bounded below on the stopped domain. Take $z=\log(1+t)$ and choose $F(u)=F(z)/2$. Monotonicity gives $F(z)-F(u)\le e^{z-H(u)}$. Markov on duration now bounds the late probability, apart from lower exits, by $K_L/(\rho F(z))$ for $t\ge1$. This proves both implications, including by subsequences the two tightness assertions. Apply them at two fixed thresholds bracketing the confirmation level with a fixed log-probability margin for the extra steps.

**Envelopes.** In (2) replace H by a lower bound for the cost, which increases $F'f/m$ in the lower drift comparison. In (1) and the duration bound use an upper cost, which decreases that product. For an $o(u)$ perturbation use linear envelopes with slopes $\lambda\pm\epsilon$ and fixed additive constants, truncating a negative lower slope to zero for a nondecreasing nonnegative cost on $u\ge0$. The asserted exponents follow by integration.

**Moments for nonnegative increments, linear subcritical profile.** Write $P=1+\rho F(U)$, $p\ge1$. Here $\rho F'(U)\le K P$, so $E\Delta P^p\le K_p P^{p-1}\eta m Z$ by the bounded multiplicative jump and (1). For $P^p(1+Z)$, the cross term is nonpositive. Its drift is bounded above by
$$
 \eta m Z(2K_p P^{p-1}-c P^p)\le K'_p\eta m Z .
$$
Consequently the probability of reaching U cutoff u before hitting is at most $K_p/(1+\rho F(u))^p$. From any live state below u the mean remaining time to hit or leave is at most $K e^{\lambda u}/\rho$ by (1), since $Z\le1$. Repeated conditional Markov bounds on blocks of twice this length rounded up to steps give an exponential tail in the number of blocks. Set $L_*=\rho^{-1/(1-\lambda)}$ and $t=sL_*$, $s\ge2$, $u=\log L_*+\frac12\log s$. The two errors are bounded by $K_p s^{-p(1-\lambda)/2}$ and $K\exp(-c s^{1-\lambda/2})$. Integrating with p arbitrarily large proves the claim and uniform integrability at every finite power.

## 2. Algorithm checks

The logit score of i in a softmax has entries $1_{i=j}-p_j$, summing to zero. Consequently the parameter direction can be expanded against the two contrast gradients with coefficients given by the F and M entries. Its exact multiplication by the affine Gram gives the U,V representation in CORE.

For REINFORCE the ascent coefficient for j is $(r_I-b_n)(1_{I=j}-p_j)$ for the sampled action I and predictable baseline $b_n$. Its expectation is $p_j(r_j-\bar r)$, with $\bar r=\sum p_i r_i$. The expected magnitude with the required sign is comparable to $p_j(1-p_j)$ for either extreme, by fixed positive gaps. The second moment is at most $K p_j(1-p_j)$. Use $1-m\ge1-p_*$ and Jensen for batches. With baseline $r_H$ every nonzero sample has the required two signs, including the score-subtraction terms. At the corner the rates are $\alpha=A(r_H-r_F)$, $\beta=C(r_M-r_H)$ for every such baseline.

For group centering the score subtraction cancels exactly. For group size G, counts $n_i$, and scale s (one for unstandardized centering), the magnitude for extreme j is
$$
 \frac{n_j}{G}\frac{|r_j-\widehat r|}{s}
 \ \asymp\ \frac{n_j(G-n_j)}{G^2}.
$$
Indeed the mean gap lies between fixed positive multiples of $(G-n_j)/G$ and s is bounded above and below on mixed groups for the stated conventions. Both sides vanish on constant groups. Taking expectations gives the factor $(1-1/G)p_j(1-p_j)$, and boundedness gives the second moments. For fixed G the corner coefficient before A or C is the magnitude of the lone outlier advantage, $(1-1/G)\Delta/(\Delta/\sqrt G+\epsilon)$ for sample SD and gap $\Delta$, or $(1-1/G)\Delta$ without standardization. This follows by conditioning one draw on the extreme. These arguments use actual sampled gradients, with no long-run replacement by their means.

## 3. Vanishing-step constants

Use the random clock $\ell=\sum\eta m$ evaluated at pre-step probabilities, and let $S=\rho F(U)$. Stop at fixed clock length D, $V\ge j$, $S\ge M$, either coordinate below −1, or a hit. For any fixed cap j, R and W are bounded on this compact V interval (here $R=rV,W=V$), so $m=O_j(\rho)$, excluding hits. On a bounded S interval, $\rho F'(U)\le K(1+M)$ by integrating on a unit interval, including negative U by compactness. Overshoots are bounded and vanish. For each rarity, U is bounded on this domain, so a deterministic finite step cap can be chosen to exceed D divided by the minimum clock increment. Lower exits have probability tending to zero.

With $\alpha_n=E\Delta U/(\eta f)$ and $\beta_n=E\Delta V/(\eta m)$, the conditional drifts per clock unit are
$$
 b\alpha_n e^{-dV}+O_j(\eta),\qquad \beta_n
$$
for S and V. Conditional second moments of their increments are at most $K_{M,j}\eta^2 m$ by the bounded scaled derivative and (1)'s ratio identity. Summed centered errors vanish uniformly in probability by the squared martingale maximal inequality, since total variance is $O_{M,j}(\eta(D+\eta))$. Drift bounds independent of the upper caps allow choosing j and M so neither binds with high probability. The S drift has a positive lower bound there since f stays bounded away from one. Thus away from an arbitrarily short initial clock interval S is bounded below in probability by a positive constant, U tends uniformly to infinity and f tends to zero. The initial interval contributes bounded drift times its length. Uniform corner convergence and integration now give
$$
 V\to\beta\ell,\qquad S\to s(V)=P(1-e^{-dV})
$$
uniformly on fixed clock intervals in probability. First passages to fixed positive V levels converge by strict increase of the limit. This argument also applies when j is a desired passage level, by using larger localization caps.

**Subcritical case.** Put $q=1-\lambda>0$. By integrating the eventual inequalities $q-\epsilon\le(\log F')'\le q+\epsilon$, $F'/F\to q$ and $F(u+z)/F(u)\to e^{qz}$ uniformly on bounded z. Monotonicity gives $U-u_\rho\to q^{-1}\log S$ uniformly for S in compact subsets of $(0,\infty)$. Hence away from clock zero
$$
 \frac{1}{e^{u_\rho}m}
 =\frac{a}{h}\frac{e^{H(U)-H(u_\rho)}}{\rho F'(u_\rho)}e^{-V}
 \ \longrightarrow\ \frac{a_0}{q}\,s(\beta\ell)^{\lambda/q}e^{-\beta\ell}.
$$
The integrand is bounded on the entire localized clock interval since H is nondecreasing, $U\le u_\rho+O_M(1)$ and h is bounded below. Integration proves the formula truncated at fixed V. For the remainder stop at $U\ge F^{-1}(M/\rho)$ with $M>2P+1$. From $V\ge j$, $S\le P+1$ at the passage with high probability, the additional upper-exit probability is at most $K e^{-dj}/(M-P-1)$ by (1). Expected stopped duration divided by $e^{u_\rho}$ is at most $K_M e^{-dj}$ by the late comparison. Send j to infinity. The lower bound uses the impossibility of a hit at bounded V on the localized paths. Moment convergence follows from §1 for linear H. In particular for linear H we have $e^{u_\rho}=(1+q/\rho)^{1/q}$. Therefore the constant for $\rho^{1/q}T$ is
$$
 \frac{a_0}{\beta d}(qP)^{1/q-1}\,\mathrm B(1/d,1/q)
$$
by substituting $z=e^{-dv}$. The factor $1/q$ in the scaled integrand comes from the reciprocal of $\rho F'(u_\rho)$.

**Critical case.** Here $F'/F\to0$, by comparing F to its integral over the last arbitrarily large fixed interval, and fixed additive shifts give unit limiting F ratio. Distinct fixed positive multiples of $1/\rho$ in F thus have inverse images separated by diverging distances. For $0<\epsilon<P$ choose j large so $s(j)>P-\epsilon/2$. Reaching j by $t=\exp F^{-1}((P-\epsilon)/\rho)$ requires, except with vanishing probability, ascending at least to $U=F^{-1}((P-\epsilon/2)/\rho)$ by t. Up to j, $E\Delta e^U\le K_j\eta$. The diverging distance makes the probability tend to zero. For the upper bound choose $z=F^{-1}((P+\epsilon)/\rho)$ and $u=F^{-1}((P+\epsilon/2)/\rho)$. Before j the S limit stays below $P+\epsilon/4$ with high probability. Thereafter the probability of reaching u before the hit is at most $K e^{-dj}/\epsilon$ up to vanishing errors by (1). To bound duration relative to $e^z$, note
$$
 e^{H(u)-z}/\rho=\frac{2}{\epsilon}\frac{F(z)-F(u)}{e^{z-H(u)}}\to0 .
$$
Indeed eventually $H'\ge1/2$, so the fraction is at most $2e^{-(z-u)/2}$. Apply the stopped duration estimate from the initial state, then send j to infinity. This proves the claimed logarithmic limit.

## 4. Fixed-step randomness and discovery

**Ordinary fixed groups at the critical slope.** Use the affine model of CORE §2 with centered groups of fixed size $G\ge2$, with or without sample standardization, deterministic strictly ordered rewards, and fixed positive step. A homogeneous group leaves the parameters unchanged. Embed at mixed groups, calling a mixed group containing M a winner event. Define $a_1$ to be the U jump on one F and otherwise H, $a_2$ the V jump on one M and otherwise H. They include the learning rate. Every positive U or V jump lies in a fixed interval $[c_*,C_*]$ by finite counts and strict gaps. Let $B=A<C$, $r=B/C$, $d=1-r$. Then for first hitting,
$$
 \boxed{\quad\rho\log(1+T)\ \Rightarrow\
 a_1 b\sum_{j\ge0}e^{-dj a_2}E_j,\qquad E_j\ {\rm iid\ Exp}(1).\quad}
$$
This has mean $a_1 b/(1-e^{-da_2})$ and variance $(a_1 b)^2/(1-e^{-2da_2})$ **for the limit law**. As the step then tends to zero these tend to P and zero, consistent with §3 since $a_1/a_2=\alpha/\beta$. A fixed confirmation streak has the same limit for sufficiently small fixed step by bracketing with a slightly higher threshold.

**Proof.** At criticality $m/f=(\rho/b)e^{dV}$, constant between winner events. Ignore homogeneous draws, whose waiting times are geometric and independent of the next mixed type conditional on the present state. Every next mixed group arrives almost surely. With j winner events so far and before hitting, the probability of a mixed group containing F divided by the probability of a winner event is at most
$$
 K f/m\le K(b/\rho)e^{-d c_*j}.
$$
Indeed the former probability is at most Gf and the latter at least $Gm(1-m)^{G-1}$. These events may overlap. Summing the conditional inequality up to and including the next winner or hit bounds the conditional expected count of F-containing mixed groups in that interval by the same upper bound. In particular infinite waiting in embedded steps for the next winner without a hit has probability zero. If $U_J$ is U after J winner events or the hit, whichever comes first, and $U_*$ its value at the hit (limit on failure), then
$$
 E[\rho(U_*-U_J)]\le K e^{-dc_*J}.
$$
Thus $U_*$ is finite almost surely. Infinitely many winners force both $m/h$ and $m/f$ to diverge when U is bounded, proving eventual hitting. The number of winner events required is at most $K(1+U_*+\log(1/\rho))$ by these same odds. The total embedded length is $O_P(1/\rho)$.

For fixed J there is no hit through J winners at small rarity since $m/h=O_J(\rho)$. First run until U reaches a large fixed level D. With probability tending to one no winner has appeared by then, since only a bounded number of mixed steps is required and the per-event winner probability along that initial segment is $O_D(\rho)$. Up to J winners after this point, $f+m\le K_J e^{-U}$, so conditional on a mixed group the chance that it has at least two non-H draws is at most $K_J e^{-U}$ (compare with exactly one non-H draw). Summing up to the first such exception costs at most $K'_J e^{-D}$, since U increases at least $c_*$ on every F-containing mixed step and at most J other steps intervene. Conditional on exactly one non-H draw, its M to F odds are exactly $(\rho/b)e^{dj a_2}$ after j lone winners. Couple by first choosing whether the group is exceptional, then using an independent uniform to select the lone outlier. Until exception this agrees with the ideal chain that always takes a lone outlier. Its F counts between successive winners are independent geometric failures with means $(b/\rho)e^{-dj a_2}$. The geometric survival formula gives convergence of their rarity-scaled versions to independent exponentials with these means multiplied by rarity. The initial bounded U contribution disappears. Let D grow after the rarity limit. This proves the claimed finite-sum limit for $\rho U_J$, and the expectation tail bound gives the infinite-sum limit for $\rho U_*$.

For the upper time comparison, before hitting, $m/f\ge\rho/b$ and $1-m\ge1-p_*$ give $h\ge c\rho$ for small rarity. Thus $m\ge c\rho^2e^{-U_*}$ and each mixed-event probability is at least $c'\rho^2e^{-U_*}$. Conditional on the entire embedded path, the geometric waits retain their parameters. On embedded length at most $K/\rho$, a union bound makes all waits at most $\exp(U_*+\epsilon/\rho)$ with probability tending to one. The factor $K/\rho$ and fixed step have negligible scaled logarithm. For the lower bound immediately after J winners, the next mixed probability is at most $K_J e^{-U_J}$. The probability of waiting fewer than $\exp(U_J-\epsilon/\rho)$ steps is at most $K_J e^{-\epsilon/\rho}$. Send J to infinity using the tail bound. This proves the distributional statement.

**Unbounded means and lack of concentration.** On a path without any M, h stays bounded below, and the ratio of the probability of any group containing M to a mixed H,F group is at most $K\rho e^{(1-\lambda)U}$. At $\lambda=1$ the first n such competitions are all won by H,F with probability at least $(1+K\rho)^{-n}$. The next mean wait for a mixed group is at least $c e^{nc_*}$, with no possible hit yet. Hence $E T=\infty$ at sufficiently small rarity despite almost sure hitting.

At $0\le\lambda<1$ and fixed $D>0$, require no M before crossing $u=\log(D\rho^{-1/(1-\lambda)})$ in U. This has probability at least $e^{-K_D}>0$. Indeed under the kernel conditioned at each competition on the H,F option, the path probability multiplier is the product of those conditional option probabilities. Its negative log is at most $K\rho\sum e^{(1-\lambda)U_i}$ along the pre-crossing states, bounded by a geometric series backwards from u using the minimum jump. At the crossing $f+m\le K_D\rho^{1/(1-\lambda)}$. With probability bounded below the following wait exceeds $D\rho^{-1/(1-\lambda)}$ in rate time. Thus no finite deterministic scaled constant is possible at fixed step. This argument uses arbitrary fixed G.

For $\lambda>1$, even with ordinary centered groups of fixed size, a first winner draw may never occur. Along no-winner histories every effective H,F group increases U by at least $c\eta$, and before the next change the probability of a group containing M divided by that of a mixed H,F group without M is at most $K\rho e^{-(\lambda-1)U}$ (use one F and otherwise H for the denominator). Sum over effective changes. Discovery probability is at most $K\rho/(1-e^{-c(\lambda-1)\eta})$. Thus at fixed step even discovery fails with high probability. For very small steps many winner draws may occur without a hit. For example take $\eta=o(\rho)$ and the first $\lfloor1/\eta\rfloor$ updates. Bounded logit movement keeps m comparable to rarity and h bounded below, so the probability of no mixed winner group is at most $\exp(-c\rho/\eta)$. Section 1 still excludes emergence in the supercritical case. This separates sampled appearance and policy establishment.

## 5. Several competitors

Write $U_i=\sum-\eta g_i$ for the inferior actions and $V=\sum\eta g_M$ (no Gram factors here). The logits are exactly
$$
 x=x_0-AU+BV,\qquad y=y_0-B^\top U+CV.
$$
All accumulated coordinates are nonnegative and nondecreasing. By conditioning on one inferior draw, its advantage magnitude is comparable to the fraction of noninferior draws in that group. Thus $E\Delta U_i\asymp\eta f_i(h+m)$, and $E\Delta V\asymp\eta m$ before the fixed hit. With fixed mixed-group bounds all jumps are at most $K\eta$. The same moment conditions apply to any algorithm satisfying these pathwise signs and conditional rates, with no need for a particular score formula. With multiple losers REINFORCE with incumbent baseline can raise another loser's logit coefficient and that example is outside this proof.

Put
$$
 s_n=\log(1+\sum_{j<n}\eta h_j(h_j+m_j)),\quad
 Z=U-ws-A^{-1}BV,\quad \|z\|_A^2=z^\top A z .
$$
Strict convexity and coercivity give the unique minimizer, with $Aw\ge\mathbf1$, $w_i((Aw)_i-1)=0$ by one-sided directional derivatives. Write $L=\log(1/\rho)$. We first establish the following uniform control up to the hit, any fixed polynomial horizon $\eta n\le e^{pL}$ and $V\le J L$ (including first exit), for fixed p,J:
$$
 \|Z\|_A\le\sqrt Q V+o_P(L). \tag{3}
$$

To prove it stop also when $\sum U_i\ge K_0 L$. Let $z_i=(AZ)_i$. Since $x_i=x_{i0}-(Aw)_i s-z_i$, with $\delta s$ predictable,
$$
 E\Delta U_i\asymp \delta s\, e^{(1-(Aw)_i)s-z_i}.
$$
The equivalence uses bounded steps and the fixed positive initial loser masses. Hence
$\sum_i z_i(E\Delta U_i-w_i\delta s)\le K\delta s$.
For positive $z_i$ use boundedness of $z_i e^{-z_i}$. For negative $z_i$ with $w_i=0$ the term is nonpositive, and on the support of w the growing negative exponential contribution dominates the positive linear one.

Apply the smoothed norm $D(Z)=\sqrt{L+\|Z\|_A^2}$ first to $\Delta U-w\delta s$ alone. The conditional mean increase is bounded above by
$$
 K[\delta s+E\|\Delta U\|^2+(\delta s)^2]/\sqrt L
$$
using the preceding inner product and the Hessian bound. The actual extra change due to $-A^{-1}B\Delta V$ is at most $\sqrt Q\Delta V$ by Lipschitz continuity. For the first changes, the sum of conditional upper bounds has expectation $O_{K_0,p}(\sqrt L)$, since $\sum\|\Delta U\|^2\le K\eta\sum U_i$ at the stop and $s\le\log(1+e^{pL})$. The sum of centered first changes has expected quadratic variation $O_{K_0,p}(L)$ by the Lipschitz bound. Markov and the martingale maximal inequality give (3). Finally the identity for U and norm equivalence show that $\sum U_i$ stays below $K_0 L$ with high probability for a sufficiently large **fixed** $K_0$ depending on p,J. This removes the extra stop.

**Early.** Stop also at $V\ge1$. Uniformly up to this stop $Z=o_P(L)$, hence $h\ge e^{-o_P(L)}$ before hitting because $x_i\le K+o_P(L)$ and $1-m$ is bounded below. Consequently $s\ge\log(1+n\eta)-o_P(L)$, and
$$
 m\le K\rho(1+n\eta)^{-\lambda}e^{o_P(L)} .
$$
Precisely, stop when the bound (3) with error $\epsilon L$ first fails, with probability tending to zero. On prior steps replace each small error by $K\epsilon L+O(1)$. Then summing the V drift to $e^{pL}$ gives $o(1)$ for $p(1-\lambda)<1$ by choosing ε small, also when $\lambda\ge1$ for every fixed p. A hit with V bounded on the good event is impossible by the same logit bound, including bounded overshoots. This proves the early assertion even without the residual condition.

**Late.** For $p>1/(1-\lambda)$ use (3) up to $V\ge JL$. From the exact equations and Cauchy–Schwarz in the A metric,
$$
 y\ge -L-\lambda s+(C-Q-\sqrt Q\sqrt Q)V-o_P(L)-K ,
$$
$$
 y-x_i\ge -L+((Aw)_i-\lambda)s+
 (C-Q-\sqrt Q\sqrt{A_{ii}-2B_i+Q})V-o_P(L)-K .
$$
The coefficient in the second line follows by substituting U into $y-x_i$ before bounding the residual. With the assumed strict margin choose $d>0$ smaller than all these V coefficients. Since $s\le pL+O(1)$ and at least one of h and the losers is bounded below prior to a hit,
$$
 m e^{-dV}\ge c\exp(-(1+\lambda p+K\epsilon)L)
$$
on the stopped good region. Reaching $JL$ without a hit is impossible there for J sufficiently large, by both logit bounds. The expected sum of $\eta m e^{-dV}$ to the stop is bounded by the drift of $e^{-dV}$, as in §1. Thus the probability of using the full horizon without a hit tends to zero when $p>1+\lambda p+K\epsilon$. Send ε down. The proof at a slightly higher threshold gives the confirmation version under the same small-jump margin.

For independent logits $A=I+\mathbf1\mathbf1^\top$, $B=\mathbf1$, $C=2$. Then $w_i=1/(k+1)$, $Q=\lambda=k/(k+1)$ and $\sqrt{Q(2-Q)}<1<2-Q$, verifying the margin. For unequal couplings take $A=I$, $B_i\ge0$ summing to less than one, and C sufficiently large. The exponent uses the sum of the couplings. Neither averaging single-loser exponents nor picking their maximum gives this result.
