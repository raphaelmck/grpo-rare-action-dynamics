# Proof of the transition laws

[proof] All arguments concern the ordinary sampled group algorithm in [THEOREM](THEOREM.md), unless the smooth example is specified. We use conditional expectations at the pre-update state. Constants denoted K may change. The step is positive and bounded above throughout. Stop at the first hit, including its triggering jump. An infinite-time sum uses monotone convergence for nonnegative terms, or the indicated martingale bound.

## 1. Rate identities and the last part of the trajectory

A group with count $n_i$ contributes $g_i=(n_i/G)(R_i-\bar R)/s$, since the centered coefficients sum to zero. Here s is the prescribed scale and the contribution is set to zero on homogeneous groups. For each extreme the absolute coefficient is comparable to $n_i(G-n_i)/G^2$ by the fixed gaps and the finitely many possible scales. Write $\Delta U=\eta D_F,\Delta V=\eta D_M$. Both D's are bounded nonnegative and their nonzero values are bounded below. Thus
$$
 E D_F=f\alpha(f,m)\asymp f(1-f),\qquad E D_M=m\beta(f,m)\asymp m.
$$
The final comparison uses $m<p_*$. Conditioning on a tagged draw gives polynomial rates. One outlier among H gives $\alpha(0,0)=Ga,\ \beta(0,0)=Gv$ and $E D_M^2=m[Gv^2+O(f+m)]$. These statements include simultaneous F,M updates. There are no independent-coordinate assumptions.

Write $H(u)=(1+\delta)u$ and $S(u)=\rho\int_0^u e^{w-H(w)}dw$. Here H with an argument denotes suppression, not the incumbent. Set $Z=e^{-dV}$. The exact identity
$$
 S'(U) f=bm Z
$$
and bounded jumps give
$$
 E\Delta S\le K\eta m Z,\qquad E(-\Delta Z)\ge k\eta m Z. \tag{5}
$$
In the second inequality use $1-e^{-d t}\ge k't$ for bounded nonnegative t, with d uniformly positive. Hence, conditionally from any stop, the expected remaining S increase and sum of $\eta m Z$ before hitting are bounded by K times the current Z. The same occupation estimate holds with $e^{-dV}$ replaced by $e^{-jV}$ for any fixed $j>0$, with constants uniform on compact positive j intervals.

For $U\le u$, before hitting, $mZ\ge k\rho e^{-H(u)}$. Indeed if h is bounded below use m/h, otherwise f is bounded below and use m/f with $U\ge0$. This gives
$$
 E[\text{rate time to hit or reach }u]\le K e^{H(u)}/\rho . \tag{6}
$$
Also, up to $V\ge J$ for any fixed J, $E\Delta e^U\le K_J\eta$ since $e^U f$ is bounded. A hit is impossible with bounded V as $m/h\le K\rho e^V$.

The proof below of the fixed-step part also works for the smooth example of §6. There one uses a fixed smaller positive exponent in place of d in (5)–(6), the indicated upper bound instead of equality in $S'f\le K mZ$, and the same bounds at bounded V.

## 2. How much S is required before a fixed amount of reinforcement?

We give precise crossing comparisons. Write $s_{\max}=\lim S(\infty)$, extracting a subsequence if necessary. For $0<x<s_{\max}$ let $u_x=S^{-1}(x)$ and call reaching this U level crossing x. The step mesh in S tends to zero uniformly on $S\le M$ for fixed M, since $S'=\rho-\delta S$ in the affine model. For any two distinct fixed interior levels the U distance therefore diverges. We need the following two facts.

* At fixed η, the probability of at least J mixed winner groups before crossing x tends to $\Pr(Z_{\eta,J}<x)$, where $Z_{\eta,J}=b a\eta\sum_{j<J}q^j E_j$. If $S(\infty)$ tends to a finite limit, the probability of **ever** having J such groups tends to the same expression with $x=s_{\max}$, also when this is zero.
* For vanishing η replace J groups by reaching $V\ge J$ for fixed $J>0$, and $Z_{\eta,J}$ by $P(1-e^{-d_0 J})$, away from equality. For the upper bound at a finite endpoint only the impossibility of reaching J if this last quantity exceeds the endpoint is needed.

**Fixed step.** Embed at mixed groups, skipping homogeneous ones. For fixed D the chance of any mixed winner before reaching $U\ge D$ tends to zero. On the no-winner path only boundedly many mixed steps are needed and each has conditional winner probability $O_D(\rho)$. At bounded V and large U, $f+m\le K_J e^{-kU}$ for some fixed $k>0$. Conditional on a mixed group, the probability of at least two non-H draws is at most $K_J(f+m)$ by comparison with exactly one non-H draw. Before J winners, summing over the visited states starting above D costs at most $K_J'e^{-kD}$ since U increases by a fixed minimum on every F-containing mixed step. Couple by first sampling the exceptional indicator and then, on ordinary steps, the lone outlier. This argument bounds the chance of **any** exception, even over infinitely many subsequent F events.

In the resulting ideal chain each F adds $a\eta$ to U and each M adds $v\eta$ to V. At stage j the M to F odds are $q_\rho^{-j} S'(U)/b$ with $q_\rho=e^{-d v\eta}$. Along a string of F steps the negative log probability of no M is exactly the sum of $\log(1+q_\rho^{-j}S'(U)/b)$. For any bounded interval in S this sum is
$$
 \frac{S_{\rm end}-S_{\rm start}}{b a\eta\,q^j}+o(1).
$$
Indeed the largest summand tends to zero, and $S'(U+t)/S'(U)=e^{-\delta t}\to1$ uniformly on a jump. These estimates also cover summation to infinity when the terminal S is bounded. A lone M consumes no S. Generate each waiting interval using an independent unit exponential threshold in this cumulative hazard. Induction over the fixed J gives the stated crossing comparisons, with an infinite wait if the available hazard is exhausted. More explicitly, on paths with partial sums separated from the cutoff, uniform hazard convergence brackets each next S location between its ideal value plus or minus arbitrarily small errors, or rules out the next event. Equality has probability zero. The initial S up to D vanishes. Let D grow last. A first winner draw belonging to an all-M group is irrelevant to this comparison, which explicitly counts mixed winner groups.

**Vanishing step.** Localize to $V\le J$, bounded S, and fixed length in the predictable clock $\ell=\sum\eta m$. Per clock unit the conditional drifts of S and V are $b\alpha Z+O(\eta)$ and $\beta$. Conditional second moments of their increments are at most $K\eta^2 m$ by bounded $S'$ and (5). The summed martingale errors vanish uniformly by the squared maximal inequality. Before either exit, V has a positive lower drift in this clock. Taking a sufficiently long fixed clock cap therefore suffices with probability tending to one. If the clock never reaches the cap at an infinite stopping horizon, the same stopped estimates follow by truncation. For interior x the state through crossing x or J lies in a bounded U,V region for each fixed rarity, so the clock necessarily advances to either the cap or an exit.

In the affine case with a **finite terminal S** and no U cutoff, there is also the possibility of finite total clock on an infinite path. For the needed upper bound simply truncate at any deterministic horizon, uniformly in that horizon, and count only completed J passages. The same estimates hold. Near clock zero, $b\alpha Z$ is bounded below because f stays away from one at bounded V. Thus after any small positive clock interval S is bounded below on still live paths with high probability. Consequently U diverges and $f+m\to0$ there. Integrating the drifts after discarding an arbitrarily short initial interval gives uniformly until the stated stops
$$
 V=Gv\ell+o_P(1),\qquad S=P(1-e^{-d_0 V})+o_P(1).
$$
This proves the comparisons. All passages can include the last jump since overshoots vanish.

## 3. From S to actual time and permanent failure

Let $S(\log(1+t))\to s$. First suppose $s<s_{\max}$. Choose an interior x strictly larger than s. The chance to cross x by t before J winners (or V level J) is bounded by $K_J(1+t)e^{-u_x}$ by §1, tending to zero by the mesh estimate. Since a hit requires passing J, this gives the upper bound of (1) by §2, sending J to infinity and $x\downarrow s$. If $s=s_{\max}<\infty$ use the ever-reaching comparison directly. Other upper bounds at infinity are trivial. For the vanishing-step upper bound with $s<P$ take J large enough and x below the limiting J requirement where needed.

For a lower bound take $0<x<y<s$, both interior. On reaching J before crossing x, the chance of later crossing y before hitting is at most $K e^{-kJ}/(y-x)$ by (5), using the minimum positive V jump in the fixed-step case. From (6) the probability of remaining before both y and the hit by t is bounded by $Ke^{H(u_y)}/(\rho t)$. This tends to zero. Indeed $w=\log(1+t)$ satisfies $w-u_y\to\infty$, and $S(w)-y$ is bounded below. For large $u_y$ use $H'\ge1/2$ to obtain
$$
 S(w)-y\le 2\rho e^{w-H(u_y)}e^{-(w-u_y)/2}.
$$
At infinite budget (6) suffices directly. Send J to infinity and x up to s. For vanishing step and $s>P$ take x above P. This proof includes the total success probability and does not infer failure merely from weak convergence of times. For confirmation over any fixed number n of evaluations the first hit gives a lower bound on time. At a higher fixed threshold $1-\epsilon$ all subsequent $n-1$ groups are entirely M with conditional probability at least $(1-\epsilon)^{G(n-1)}$. This gives the matching upper comparison by allowing the extra steps, then taking ε to zero. It applies also to the inner laws below because the limiting statements are threshold independent and the additive update shift is negligible.

The explicit CDF in the theorem also follows by partial fractions for the finite sum of exponentials. Its survival coefficients at scale $q^j$ for terms 0 through n are $(-1)^j q^{j(j+1)/2}/[(q;q)_j(q;q)_{n-j}]$, dominated by a summable sequence as n increases. This proves the infinite formula without numerical inversion. The first exponential ensures continuity, and any interval of positive length inside the positive axis has positive probability by controlling a finite prefix and the independent small tail. This proves the nontriviality and uniqueness of the order-$\rho$ window for nonvanishing steps approaching a fixed positive value.

## 4. A deterministic separating curve and its stochastic error

Throughout §§4–5 take $\delta/\rho\to c_*>0$. Put $L=\log(1/\rho)$. In the coordinates $(u,z)=(U,e^{-dV})$ the deterministic mean flow has
$$
 \frac{dz}{du}=-\frac{d\rho}{b}e^{-\delta u} R(f(u,z),m(u,z)).
$$
We now construct its solution l decaying at infinity, without assuming the stochastic path follows this flow.

**Existence and expansion.** On any fixed band $k\le e^{\delta u}z\le K$ with $0<k<K<\infty$ the two odds against H are bounded by $K'e^{-\omega u}$ and $K'\rho e^{-\omega u}$, since $1+\delta-\delta/d=\omega$. Thus $1-f$ stays bounded below, and R and its derivative in the scaled coordinate $z e^{\delta u}$ satisfy
$$
 |R-R_0|+|\partial_{z e^{\delta u}}R|\le K' e^{-k'u}
$$
by smoothness and the explicit odds. Substitute $l(u)=e^{-\delta u}g(u)$ into (2). The map on g equals the constant $d\rho R_0/(b\delta)\to1$ plus a function bounded by $K'\rho e^{-k'u}$. It maps the closed uniform band $1/2\le g\le2$ into itself, with sup norm Lipschitz constant $O(\rho)$, so has a unique fixed point there. Any solution with fixed positive upper and lower bounds on g lies in the same band eventually. Differentiation gives
$$
 |l'|\le K\rho e^{-\delta u},\qquad |l''|\le K\rho e^{-\delta u}.
$$
For the latter bound differentiate along the curve using the bounded logarithmic derivative. In particular l is strictly decreasing. At every fixed u, $l(u)\to1$, so f,m there converge to $f_b(u),0$. Dominated convergence applied to the remainder in (2) gives the stated expansion, including the term from $d=d_0-(A/C)\delta$. The map and its fixed point are continuous in $\delta/\rho$ near $c_*$ by uniform contraction (the constant term is explicit and the remainder is uniformly integrable). Thus the local level $l(0)=1$ exists by bracketing the expansion, and every such level has the displayed expansion. No uniqueness of a root as a function of δ is required.

**Key uniform bound.** For $D=Z-l(U)$ and the rate values at the actual policy, let $R_l=R(f(U,l(U)),m(U,l(U)))$. Then, with constants uniform before hitting,
$$
 Z\,|\alpha R_l-\beta|\le K e^{-k U}|D|. \tag{7}
$$
For $Z\ge l(U)/2$ the actual and curve odds are exponentially small in U up to constant factors. When $Z/l$ is between 1/2 and 2, apply the mean value theorem in log z. For larger ratios use $Z\le2|D|$ and subtract the corner rates. For $s=Z/l<1/2$ use $|D|\ge l/2$ and the odds bounds $K e^{-\omega U}s^{-1/d}$ for either action. Hence $s(f+m)\le K e^{-kU}$ by bounding probabilities by the minimum of one and these odds and raising the latter to a fixed power smaller than $\inf d$. Subtract the corner constants using the globally Lipschitz **polynomial** rates, without dividing by the possibly small actual $\alpha$. This proves (7). The same estimates give $Z(f+m)\le K e^{-kU}$.

**Occupation.** We need
$$
 E\sum\eta m e^{-kU}=o(1) \tag{8}
$$
for every fixed $k>0$. Before the hit, either h or f is bounded below. Using m/h or m/f gives $V\le K(1+L+U)$, also up to a bounded overshoot. Pathwise, summing $e^{-kU}\Delta V$ in unit U bands starting at $U\ge L$ costs at most $K(1+L)e^{-kL}$. Such bounds on expected sums also apply to $\eta m$ in place of $\Delta V$ by conditioning. Up to $U=L$ or $V=1$, h is bounded below before the hit and $m/f\le K\rho$, hence $E\Delta V\le K\rho E\Delta U$. The expected V spent is at most $K\rho(L+1)$, including overshoot. If the V stop happens first, the remaining V spent below $U=L$ is at most $K(1+L)$ on an event of probability at most $K\rho(L+1)$. This proves (8). For fixed small rarity the same proof gives a finite bound uniform in vanishing step.

**Stochastic transverse displacement.** Taylor expansion and $f\rho e^{-\delta U}/b=mZ$ give
$$
 E\Delta D=\eta d mZ(\alpha R_l-\beta)+O(\eta^2 mZ).
$$
For the l remainder use $E D_F^2\le K f$ and the bound on $l''$. By (7) the leading term can be written $b_n D$ with $|b_n|\le K\eta m e^{-kU}$. Write M for the martingale of centered increments of D. Its total expected quadratic variation is $O(\eta)$ by (5) and
$$
 E(\Delta Z)^2\le K\eta^2 m Z^2,\qquad
 E(\Delta l)^2\le K\eta^2\rho m Z .
$$
The second bound uses the derivative of l and nonnegative δ. The Taylor remainders sum in absolute expectation to $O(\eta)$. By (8) $\sum |b_n|=o_P(1)$. Taking running suprema in the recursion yields
$$
 \sup_n|D_n-D_0-M_n|=o_P(|D_0|+\sqrt\eta). \tag{9}
$$
All paths are stopped at the hit or continued indefinitely on failure. The terminal values exist by monotonicity and the martingale bound.

On no hit U must diverge almost surely. Otherwise V is bounded too by the pre-hit inequality and the mixed F probability stays bounded below on such a compact set, impossible indefinitely (take a countable union of bounds). Hence on failure $D_*=Z_*\ge0$. At a hit, m/h is bounded below and
$$
 Z_*/l(U_*)\le K\rho^d e^{-[d(1+\delta)-\delta]U_*}=o(1).
$$
In particular **success is equivalent to $D_*<0$** for all sufficiently small rarity. Because $D_0\to0$, (9) gives $Z_*\to_P0$ on both outcomes in the sense $\Pr(Z_*>\epsilon)\to0$.

For fixed small rarity and step tending to zero, (8) instead gives $\sum |b_n|=O_P(1)$ and $\max |b_n|\to0$. The exact linear recursion with predictable coefficients gives $D_n=D_0\prod_{i<n}(1+b_i)+o_P(1)$ uniformly, for example by applying the discrete integral inequality to the difference using the uniform unweighted martingale bound. The product stays bounded away from zero in probability by $\exp(-2\sum |b_n|)$. Thus for nonzero $D_0$ the terminal sign agrees with it with probability tending to one. The same sign property for the deterministic flow follows by integrating the corresponding scalar equation with integrable coefficient, using the occupation proof with rates in place of conditional means. On the curve itself z stays positive at each finite u and m stays small, tending to zero as u tends to infinity. This justifies calling (2) the separating curve.

**Gaussian limit.** With $D_n$ stopped as above, the predictable quadratic variation of $M/\sqrt\eta$ differs by $o_P(1)$ from
$$
 d^2 G v^2\sum\eta m Z^2.
$$
Indeed the l part is negligible in second moment, including its covariance by Cauchy–Schwarz. For Z, expand the squared jump and use the conditional second moment of $D_M$ from §1. The error terms are bounded in expectation by a constant times $\eta E\sum\eta m Z+E\sum\eta m Z^2(f+m)$, tending to zero by (5), (7)'s companion bound and (8). This includes the squared conditional mean. Similarly, telescoping $Z^2$ gives
$$
 1-Z_*^2=2d Gv\sum\eta m Z^2+o_P(1)
$$
since the centered error has variance $O(\eta)$. Therefore the limiting variance is $d_0 v/2=\sigma^2$. Normalized jumps are bounded by $K\sqrt\eta$. The martingale central limit theorem yields $M_*/\sqrt\eta\Rightarrow\mathcal N(0,\sigma^2)$. For clarity, one can truncate each row to a deterministic length with omitted expected normalized quadratic variation tending to zero. Stop if the accumulated conditional variance exceeds $\sigma^2+1$. The stopped variance is bounded and tends to $\sigma^2$. For normalized differences X and conditional variance w, the conditional expectation of $\exp(itX+t^2 w/2)$ differs from one by $O_t(\sqrt\eta\,w+w^2)$. Telescoping the product, whose modulus is bounded, gives the normal characteristic function. The variance stop is negligible.

Combining this limit with (9) and the terminal sign criterion proves (3), including diverging normalized offsets. No mean-field hitting result was used to replace the random policy.

## 5. Inner times, and the two orders of limits

Suppose now $z_\rho\to z$ finite, and put $s=\sigma\sqrt\eta$. On success $l(U_*)/s=-D_*/s+o_P(1)$ by the hit inequality and tightness. Since $l(u)e^{\delta u}=1+o(1)$ uniformly, the joint limit in (4) follows immediately **with $U_*$ in place of $\log(1+T)/\omega$**. We justify the time substitution, which requires care for arbitrarily small steps.

First $\sup|D_n|/s$ is tight by (9). Also, after the first time $Z\le K s$ for any fixed K, the supremum of $|D_n-D_*|/s$ tends to zero in probability on paths reaching that level. In fact (9) gives the uniform drift error, and restarting the variance bounds from that time gives remaining expected quadratic variation at most $K'\eta (Ks)$ by (5). Use the squared maximal inequality conditionally.

Fix $x>0$ and let $u_x=\delta^{-1}\log(1/(sx))$. For any $y>x$, success with $e^{-\delta U_*}\ge sy$ implies $U_*\le u_y$. Except on an arbitrarily small probability event the entire path then satisfies $Z\le K e^{-\delta U}$ by tightness of $\sup|D|/s$. Up to any cutoff u in this band, expected rate time before hit or band exit or U crossing is bounded by
$$
 K' \rho^{-1} e^{\omega u}. \tag{10}
$$
To see this, on $j\le U<j+1$ put $v_j=\delta j/d$. Here $V\ge v_j-O_K(1)$. The two odds imply
$m\ge k_K\rho e^{-\omega j}\exp[d(V-v_j)_+]$
by considering whether h or f is bounded below. The sum of $\exp[-d(V-v_j)_+]\Delta V$ in this band is bounded pathwise by a constant by monotonicity and bounded jumps. Replace $\Delta V$ by $\eta m$ in expectation and sum the geometric bound over j. This proves (10). Since $\delta\asymp\rho$, $(1/\rho)\exp[\omega(u_y-u_x)]\to0$. Use (10) with $u=u_y+1$ and Markov. With probability tending to one on the indicated event the time is below $\exp(\omega u_x)-1$.

Conversely, take $0<y<x$. On success with $e^{-\delta U_*}\le sy$, the path through $U=u_x$ satisfies $Z\ge k e^{-\delta U}$ except on arbitrarily small probability events, for some $k>0$ depending on x,y and the tightness bound. Indeed when $l(U)$ is much larger than s, use the running supremum bound. When $l(U)\le K' s$, Z has already reached a fixed multiple of s, so $D_n=D_*+o_P(s)$ and $D_*\ge-sy(1+o(1))$. Since $l(U)\ge sx(1-o(1))$ the claim follows. Use this same argument through $u_{x'}$ with $y<x'<x$. Inside the lower band $E\Delta e^{\omega U}\le K\eta$, because $e^{\omega U} f\le K$ from $V\le\delta U/d+O(1)$. The probability of crossing $u_{x'}$ by $\exp(\omega u_x)-1$ before band exit is at most $K\exp[\omega(u_x-u_{x'})]+o(1)\to0$. Failure automatically gives infinite time. Sending y to x from both sides proves the substitution at every positive continuity point. The terminal sign gives the mass at zero and the stated joint convergence.

For the other order of limits, $E Z_\eta=b a\eta/(1-q)=P+O(\eta)$ and $\mathrm{Var}(Z_\eta)=(ba\eta)^2/(1-q^2)\sim P^2\sigma^2\eta$. The weighted independent sum centered and divided by its SD converges to a standard normal since its sum of normalized third absolute moments is $O(\sqrt\eta)$. Thus at $c=c_*$, $\Pr(Z_\eta<P)\to1/2$. In the reverse order use the fixed-rarity product argument in §4 and the expansion of l. For $G=2$ with sample standardization, $\alpha=Ga(1-f),\ \beta=Gv(1-m)$, so $I_b=\int f_b/(1-f_b)=b/(1-b)$. This gives the numeric counterexample in the theorem.

## 6. A controlled perturbation of geometry

Take $0<p<1$, $H(u)=(1+\delta)u+p\log(1+u)$ on $u\ge0$. Continue H to the left with its tangent at zero. The resulting link is continuously differentiable with Lipschitz derivative. One may smooth the negative-side extension while preserving the positive-side formula and a nonnegative bounded derivative. Train two Euclidean parameters initially zero by ordinary sampled ascent with
$$
 x=x_0-\theta,\qquad y=y_0-H(\theta)+\sqrt D\,\psi ,
$$
where $D>\sup H'$ uniformly. The Gram has entries $(1,H';H',D+(H')^2)$ and determinant D. Put $U=\sum-\eta g_F$, $V=\sum D\eta g_M$, $R=\sum\eta H'(\theta)g_M$. Then $\theta=U-R,\ \sqrt D\,\psi=V$, so
$$
 x=x_0-U+R,\qquad y=y_0-H(U)+W,\qquad
 W=V+H(U)-H(U-R).
$$
Here $0\le R\le(\sup H'/D)V$, $W\ge V$ and $W-R\ge kV$ for fixed positive k. At bounded V and large U, $W-R=V+o(1)$ uniformly in the joint limit since $H'\to1$ there. Thus the exact ratio is $m/f=(S'(U)/b)e^{W-R}$, and the estimates in §1 hold with $Z=e^{-kV}$ and the indicated inequalities. In §2 the lone-outlier hazards on the high-U region acquire a multiplicative factor tending uniformly to one as the initial U cutoff in §2 grows after the rarity limit. Even though a winner changes R, F steps alone leave R unchanged. The limiting q is now $\exp(-v\eta)$ with $a,v$ computed using 1,D as the U,V multipliers, not the instantaneous yy Gram.

Here $S'(u)=\rho e^{-\delta u}(1+u)^{-p}$. Its maximum on $S\le M$ tends to zero: on bounded u it is $O(\rho)$, and far out its logarithmic derivative tends uniformly to zero in the iterated limit. Compare to the integral over the preceding arbitrarily large fixed interval. The same property justifies the Riemann sums in §2 by sending the initial U cutoff to infinity. The proof of (1) therefore applies at fixed step. If $\epsilon_\rho=\rho^{1/(1-p)}$ and $\delta/\epsilon_\rho\to c$, substitution gives
$$
 S(z/\epsilon_\rho)\to\int_0^z t^{-p}e^{-ct}\,dt .
$$
For $c>0$ the endpoint is $\Gamma(1-p)c^{p-1}$ by dominated convergence. For $c\le0$ it diverges by the fixed-z lower bounds. For positive $\delta/\epsilon_\rho\to\infty$ the endpoint tends to zero by the same gamma integral bound. Thus the limit distribution, including failure, uses this integral in place of $L_c$ and the new q. In particular at the affine critical scale $\delta=c\rho$ with $c>0$ success here tends to zero. A bounded accumulated correction tending to a constant would instead just change the opportunity scale by a constant multiplier, provided the same mixed-event comparison holds.

## 7. A separating prediction against the ideal exponential race

Keep G=2, but in a control set the update on an F,M group to zero. A homogeneous group and an F,M group still use one step of elapsed time. The remaining H,F and H,M changes are unaltered. This is precisely the two-color embedded chain. When $\delta>0$ its successive effective events have M/F odds $(\rho/b)e^{d v\eta j-\delta a\eta n}$ after n competitor and j winner increments. By independent exponential embedding [lit, see PRIOR_ART], the probability of eventual **M monopoly in this chain** is
$$
 \Pr\left\{(b/\rho)\sum_{j\ge0}e^{-d v\eta j}E_j
 <\sum_{n\ge0}e^{-\delta a\eta n}E'_n\right\}.
$$
The event is different from finite-threshold crossing. To see the formula directly, merge the arrival epochs of two independent birth processes with interarrival means as in the two sums. Exponential memorylessness gives the stated odds at each event. The process with earlier accumulation time makes infinitely many jumps before the other, which has made only finitely many. Equality has probability zero. Multiplying both times by $\rho a\eta$, the right side concentrates at $1/c$ when $\delta/\rho\to c>0$ and η is fixed. This is the elementary race behind the outer success formula.

For the control, (3) and (4) hold with $l_{\rm control}(u)=[d\rho v/(b\delta a)]e^{-\delta u}$. Here are the required changes in the proof. The two rates are exactly $2a h,2v h$. Replace m by mh in the occupation and variance estimates and f by fh in the U bound. Both cancel in their ratio. The transverse drift's first-order term vanishes identically. The variance computation uses $E D_M^2=2v^2 mh$, with negligible squared mean since $Z mh\le K e^{-kU}$ as before. The bound (8) for mh follows by the same early ratio and pathwise V argument. On compact U,V ranges h has a positive minimum at fixed rarity. In the duration estimate (10), $h\ge k\rho^{r/d}$ before the hit: when f is bounded below, $dV\le\delta U+\log(1/\rho)+K$ and $x\le K-\omega U+(r/d)\log(1/\rho)$. Thus (10) loses at most a polynomial factor in inverse rarity, harmless in its use. The lower-time comparison needs only the same upper U bound. This proves the claimed finite-budget comparison independently of the exact monopoly probability.

With A=1,C=2,b=.25 and unstabilized sample SD, put $s_1=a\eta=\eta/\sqrt8$. Choose $\delta=4\rho/(1+4\rho)$ so $l_{\rm control}(0)=1$ exactly. Set $s_1=4\rho^2$. Then $\sigma\sqrt\eta=\sqrt2\,\rho$. The unmodified field has $l(0)-l_{\rm control}(0)=(4/3)\rho+o(\rho)$, entirely from $I_b$. For any $x>0$ take the common budget with
$$
 \log(1+t)=-\frac{\omega}{\delta}\log(x\sqrt2\,\rho).
$$
The two incidence limits are respectively $\Phi(4/(3\sqrt2)-x)$ and $\Phi(-x)$. The nonvanishing contrast isolates the nonuniformity of the sparse comparison approximation. In particular it cannot be obtained by simply applying the outer law jointly at shrinking steps.
