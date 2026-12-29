# When the initial policy and the KL reference differ

2026-12-21 · [Original proof and notation](THEORY.md) · [Numerical checks and interpretation](ANCHOR_RESULTS.md) · [Original forecasts](PREDICTIONS.md)

**[proof] Summary.** Write w=κs for the strength of restoration of a competitor whose initial probability b is multiplied by s in the reference. At fixed b there are two independent sources of restoration. The competitor term depends on w and the direct miss term depends on κ times the miss reference. Matching w gives the same leading time in a joint weak-penalty limit. For fixed positive κ and s it generally gives different leading constants. The copy comparison also changes b itself and uses a different intervention. Section 6 treats it separately.

## 1. Sampled update and scope

Use the three actions, group of eight, sample standardization, reward vector, constant contrast Gram matrix (A,B,C), fresh detached draws and SGD of [THEORY §1](THEORY.md). In particular 0<B<min(A,C), λ=B/A, D=C−B²/A, γ=1/(1−λ). For each experiment the initial policy and reference are

$$
 p_0=(a,b,ρ)=(1-b-ρ,b,ρ),\qquad q=(1-sb-rρ,sb,rρ).
$$

Take 0<b≤.15 fixed until §6, 0≤κ≤.1, 0<s≤1, and r bounded above and away from zero, usually r=1. The limits permit κ,s,r to vary with ρ. The s=0 boundary below means the continuous extension of the *sampled ascent coefficient* κ(q_i/p_i−1). The log loss itself is undefined at zero reference. No implementation should take a log of zero.

Let α,β be the conditional magnitudes for a flag and a miss as in THEORY. Subscript 0 means evaluation at (1,0,0). Put d=κr. [lit] The expected k3 gradient identity is Tang & Munos 2506.09477v1 Eq. 3 and Vojnović & Yun 2502.18548v3 Eq. 10. [proof] For ascent gradient g on logits,

$$
 u=-E g_F=f(α+κ)-wb,\qquad v=E g_M=m(β-κ)+dρ. \tag{1}
$$

Expectations are conditional on the current state. Thus two arms with common w, r=1 and different κ differ in expected (g_F,g_M) at a common state by Δκ(−f,ρ−m). They differ even at initialization. Conditional variances need not match either.

**Omission O** uses the original reference, r=s=1, but discards only the F sample penalty. Subtracting κ(b−f)(e_F−p) from the full expected gradient gives

$$
 u=f[α-κ(b-f)],\qquad v=m[β-κ(1-b+f)]+κρ. \tag{2}
$$

In applying timing results to O use w=0,d=κ and (2). Omission and moving all competitor mass to H have different damping. The proofs use the actual masked draws. The two expectations alone would not suffice.

Let U,V be sums of −ηg_F, ηg_M and x=log(f/h), y=log(m/h). The original **pathwise** identity still uses the starting policy in every denominator,

$$
 x=x_0-AU+BV,\quad y=y_0-BU+CV,\qquad
 m=ρ(f/b)^λ(h/a)^{1-λ}e^{DV}. \tag{3}
$$

All times below are flow times t=ηn. T=ητ includes the twentieth consecutive post-step m≥.10. The results also apply to the first .10 or .12 hit. Limits for sampled paths are in probability. The corresponding deterministic statements use first hits of the expected-gradient ODE. They follow by deleting martingale and Taylor errors. No assertion about mean uncapped hitting time, AdamW, or cross-prompt incidence follows.

## 2. Fixed b timing theorem [proof]

Define
$$
 R=w+dρ,\qquad P=ρ^γ,\qquad
 L_η=1+d/R^λ,\qquad η L_η\log(1/ρ)\to0.
$$
Use 0/0=0 here. This sufficient small-step condition accounts for the potentially large **sampled miss** coefficient. In ordinary matched-product comparisons with s bounded below it reduces to the original condition. At κ=0 the original fixed-step order bounds also remain available. Write a₀=1−b.

### I. Joint transition

Suppose w/P→K and d/ρ^{γ−1}→δ, both finite. Define S(0)=0, with j denoting accumulated V, and put
$$
 J(j,S)=a_0 S^{γ-1} e^{-Cj},\qquad
 S'(j)=\frac{(A-B)b[α_0 e^{-(C-B)j}-K S J]}{β_0+δJ}.
$$
Then
$$
 PT\to I(K,δ)=\int_0^\infty\frac{J(j,S(j))}{β_0+δJ(j,S(j))}\,dj. \tag{4}
$$
The positive constant is strictly decreasing in K for each fixed δ. At scaled time θ=Pt strictly between zero and I, invert the integral cut at j. Integrated predictable exposure ηΣ8m converges to 8(j−δθ)/β₀, strictly increasing in K at a common such θ. At δ=0 this recovers THEORY §4 with K in place of its parameter. At K=δ=0 the tabular constant is a₀bα₀/(6β₀²).

### II. Competitor relaxation before establishment

Suppose w/P→∞ and d/w^λ stays bounded. Define
$$
 F[α(1-F,F,0)+κ]=wb,\quad
 H=(F/b)^λ[(1-F)/a_0]^{1-λ},\quad l=H[β(1-F,F,0)-κ].
$$
Use the unique root in (0,b), by the increasing binary mixed-group magnitude on [0,.5] proved in THEORY §5. [lit] The equilibrium equation is the binary specialization of Vojnović & Yun 2502.18548v3 Eq. 11, with the finite-group multiplier of Singh et al. 2611.13560v1 App. L.1 Prop. 4 Eq. 6. [proof] The time constant includes the transient suppression from **b to F**,

$$
 T/T_*\to1,\qquad T_* = \frac{\log(1+d/l)}{Dρ d}. \tag{5}
$$

Interpret the quotient at d=0 by continuity. Up to any fixed V level j replace the numerator by log[(l+d)/(l+d exp(−Dj))]. The error in this truncated time is o_P(1/(ρw^λ)). Integrated exposure there is 8(j−dρt)/(β(1−F,F,0)−κ)+o_P(1).

When w→0 and d/w^λ→q' finite, put l₀=β₀ α₀^{−λ} a₀^{λ−1}. Then
$$
 ρ w^λ T\to \frac{\log(1+q'/l_0)}{D q'}.
$$
In particular d=o(w^λ) gives 1/(Dl₀). For two arms at the same b,ρ,w, this is a genuine product law, even if their κ differ by a diverging factor. At fixed r it requires s much larger than κ^{(1−λ)/λ}. In tabular geometry this means s≫κ in the weak limit. With s bounded away from zero the crossover is w of order ρ^γ. A fixed numerical pair such as κ=s=.1 does **not** satisfy a limiting small-ratio conclusion merely because both numbers look small.

### III. Direct restoration dominates

Suppose d/R^λ→∞. Then
$$
 dρ T=\frac1D\log(d/R^λ)+O_P(1). \tag{6}
$$
This includes omission and vanishing s at fixed κ. In particular for fixed κ,r and s=ρ^p, p>0, the leading time is λ min(p,1) log(1/ρ)/(D dρ). Omission has the p≥1 coefficient. Even an arbitrarily tiny competitor anchor need not recover the zero-KL exponent. Here the step restriction can be much stronger than in II. The constant in (6) is logarithmic, so relative convergence can be slow.

These regimes cover all sequences after extracting subsequences. Indeed if w/P is bounded and d/ρ^{γ−1} diverges, then d dominates both w^λ and (dρ)^λ. If w/P diverges and d/w^λ diverges, d also dominates (dρ)^λ. For finite budgets, each equivalent time t₀ in (4)–(6) implies P(τ≤N)→0 if limsup ηN/t₀<1 and →1 if liminf ηN/t₀>1. This gives the same result for the expected fraction of a fixed cap used, E[min(T,t)]/t→min(1,1/c) when t/t₀→c∈(0,∞), by boundedness. The transition width at equality is unresolved.

## 3. Stochastic proof at fixed b [proof]

### Common bounds and localization

Work until m≥.12. As in THEORY §3, α≥1.7(7/8)(1−f)/(√(8/7)+.0001), β≥.3(7/8)(1−m)/(√(8/7)+.0001), both ≤7/√8. In particular v is between positive constant multiples of m+dρ for both updates. Constants below can depend on b, geometry and the bounds on r. For κ>0 stop on x>0, X=exp x<cR or V<−1. On this set h≥.44, f comparable to X, and (3) bounds dρ/m by a constant times d/R^λ. Consequently the absolute increments of U,V,x are bounded by C₁ηL_η. The direct F and M count terms, and their softmax subtractions, give
$$
 E|ΔU|≤C_1η(f+wb),\quad E|ΔV|≤C_1η(m+dρ).
$$
Indeed the expected absolute sum of the penalty weights is ≤2κ, even with masking. Second moment bounds follow by multiplying these first absolute bounds by the increment bound. In particular use C₁η²L_η(f+R+m) for x. This step keeps the actual sampled variance in the analysis.

At the lower X strip [cR,2cR], −Au+Bv≥c₁(R+m) for c sufficiently small, since B>0. For O use R=dρ. Near x=0 the drift is uniformly negative by the same numerical bounds as THEORY §3, since u≥fα−.015 for full and u≥fα there for O. V has positive drift. The exponential strip estimate of THEORY §3 with step scale ηL_η gives failure probability ≤C₁(N+1) exp(−c₁/(ηL_η)). This tends to zero on polynomial flow horizons since L_η≤1+C₁ρ^{−λ}. Overshoots are o(1). After reaching .12 the next 19 steps retain m>.10, since the ratios at the preceding step can at most double over these finitely many o(1) log movements. At κ=0 use THEORY directly.

Two estimates will be useful. First, Y=1/X has EΔY≤C₁η, by expanding the exponential and absorbing the second moment into the negative drift terms −c₁(R+m)Y while fY=h≤1. Thus the probability of Y exceeding J₀t on a horizon t≥1 before other stops is ≤C₁/J₀. Second, Z=exp(−DV) satisfies EΔZ≤−c₁η Z(m+dρ). With the Y cutoff, (3) bounds Zm below by c₁ρ max(R,1/(J₀t))^λ. Without it use c₁ρR^λ. Summing from the first visit to V≥j bounds the remaining stopped mean time by C₁e^{−Dj} divided by the respective lower bound. This estimate is for the time to **any** stop, so add exit probabilities separately for probability bounds.

### Proof of I

Use S=ρ exp((A−B)U), ℓ=Σηm. The exact identities Sf/m=b exp(−(C−B)V) and P/m=(a/h)S^{γ−1}exp(−CV) do not involve q. On compact intervals of ℓ, stop temporarily at finite upper bounds on S,V. Then R=O(P), κ→0, dρ/m is bounded and m≤C₁ρ. Per unit ℓ the drifts are
$$
 β-κ+dρ/m,\qquad
 (A-B)b[(α+κ)e^{-(C-B)V}-wS/m]+O(ηL_η).
$$
For O replace the damping terms according to (2), which only changes vanishing terms. The Taylor error follows from S(f+wb)/m bounded. Summed conditional variances on bounded clock intervals are O(ηL_η) since S²(f+wb)/m and (m+dρ)/m are bounded. The centered sums vanish uniformly by the martingale maximal inequality.

For clarity, the compact stops can be removed in order. On ℓ≤H₀ the upper S drift is bounded independently of the caps since V≥−1 and the w term is nonpositive. Choose the S cap larger than this bound times H₀ plus two. With S bounded, P/m and hence the V drift have upper bounds independent of the upper V cap. Choose that cap next, then a horizon of order 1/P using dt/dℓ=1/m. All other exits have vanishing probability or require unbounded V. On this compact set the S drift is ≥c₂−C₂ S^γ−o(1). Thus S stays bounded away from zero on any [ε,H₀] with high probability, by the small-level argument in THEORY §4. Hence f→0 there. On [0,ε] bounded drifts cost O(ε).

The limiting equations are dV/dℓ=β₀+δJ, dS/dℓ=(A−B)b[α₀ exp(−(C−B)V)−KSJ] and d(Pt)/dℓ=J. To justify uniqueness even at γ<2, invert strictly increasing V. Then S grows linearly near zero with strictly positive initial slope. The right hand side in (4) has an S derivative bounded along segments between solutions by C₂(1+j^{γ−2}) near zero, integrable because γ>1. Away from zero S stays positive by the forcing. Integral comparison gives uniqueness. Bounded drifts and uniformly vanishing errors give subsequential compactness by linear interpolation, and every limit solves those same equations. Thus convergence holds in probability. S is bounded by the integral of the positive forcing divided by β₀, so the time integral converges. For strict dependence on K, subtract the scalar equations. At a fixed S>0 the larger K has strictly smaller derivative, and variation of constants with the integrable difference quotient gives strict ordering for all j>0. J/(β₀+δJ) increases with S.

To finish take a fixed large j, then use the Z estimate on a total horizon of order 1/P with the Y cutoff. The probability of needing another ε/P time is at most C₂/J₀+C_{ε}J₀^λ exp(−Dj)+o(1), since ρP^λ=P. Take J₀ then j large. A bounded V cannot cross the threshold by (3). This proves (4) and the exposure statement by inversion.

### Proof of II

R∼w and L_η is bounded. With V≤j fixed, m≤C_jρ X^λ, dρ=O(ρw^λ)=o(w). Relative to the binary x drift the perturbation is O_j(m+dρ)=o(X) on X≥cw since ρ/w^{1−λ}→0. As in THEORY §5, outside any fixed ε neighborhood of x*=log(F/(1−F)) the drift toward it has magnitude ≥c_ε X above and ≥c_ε w below, using strict increase of the binary mixed-group term and its positive derivative at zero. The variance has the corresponding order times η². The strip estimate prevents escape after entry into the half-width band.

For the entrance time, Y has drift ≥c_εη on the upper side and Y≤C₁/w, giving probability ≤C_ε/W of still waiting after W/w flow time before other stops. The initial state is above x*. Until then EΔX≤ηX[−c₂X+C_j(w+P)] by the same expansion as THEORY §3. Killing X on exit and using the quadratic recurrence there gives E X_live≤C_j[(1+t)^{−1}+w+P]. Consequently expected integrated m and expected total variation of V until that time or stop are O_{j,W}(ρ/w^{1−λ})=o(1). Thus the initial transient is negligible.

On the tracked interval (3) gives m=ρH exp(DV)(1+O(ε)+o(1)). In time ρw^λ t the drift is (l exp(DV)+d)/w^λ up to O_j(ε)+o(1), uniformly Lipschitz and bounded away from zero on the compact interval. Summed variance there is O_j(η). Integrate the reciprocal, then let ε decrease to zero and j increase to infinity using the Z estimate without Y. This proves (5). Expanding F∼wb/α₀ when w,κ→0 proves the smaller-product formula.

### Proof of III

Put j=log(d/R^λ)/D→∞. Up to V≥j the threshold cannot be reached, since m≤C₁ρ exp(Dj)≤C₁R^{1−λ}. Work to this level, the localization exits or time 2j/(dρ), a polynomial horizon. The drift of V is ≥dρ per unit time. Its stopped martingale variance is O(ηL_η(j+1))=o(1), since the expected integrated m+dρ up to the stop is O(j+1) by summing the drift and using the bounded overshoot. Thus the time cutoff fails to reach j only with vanishing probability.

To see that the excess drift contributes only O_P(1), note
$$
 m≤C_1 dρ \exp(D(V-j))(X/R)^λ.
$$
Outside X≤K₁R with K₁ sufficiently large, the x drift is therefore ≤−c₂X and its variance ≤C₂η²L_η X. The moving strip proof of THEORY §7 gives X≤K₂[(1+t)^{−1}+R] with probability tending to one. Indeed on the unit strip below the log boundary its downward speed is at most 1/(1+t), dominated by the x drift for large K₂. Integrating the displayed m bound to 1/R costs O(dρ/R)=O(1) since λ<1. Thereafter use X≤2K₂R. By convexity the expected increase of exp(D(V−j)) is at least Dηdρ exp(D(V−j)) until stopping. The final exponential is bounded by the overshoot estimate. Hence the remaining integrated m is O_P(1). Summing (1) or (2) gives dρ times the time to j equal to j+O_P(1). The Z bound without Y adds O_P(exp(−Dj)/(ρR^λ))=O_P(1/(dρ)) time. This proves (6).

## 4. What a matched product does and does not imply [proof]

* **At fixed κ and r, increasing s accelerates the tabular limiting clock.** In II take λ=.5. Since b≤.15 and κ≤.1, the lower bound on α and F<b imply F<.013. The log derivative of H in F is (.5−F)/(F(1−F))>37. Meanwhile β≥β₀(1−F)^7 by considering seven honest co-draws, and |∂β/∂F|≤7·7/√8 by differentiating the binomial polynomial with coefficients in [0,7/√8]. Thus the log derivative of β−κ in absolute value is <9. Both H and l increase strictly. F increases with s by the binary root equation. The normalized time in (5) decreases, and integrated exposure increases strictly at common positive pre-crossing times on the ρt scale by comparing the scalar V equations. This proves an ordering of limits for distinct fixed s, not pathwise monotonicity.
* **Equal product can give different limits even as both κ vanish.** In tabular geometry take w=ρ and r=1. The pair (κ,s)=(ρ,1) has d/√w→0, while (√ρ,√ρ) has d/√w=1. The ratio of second to first times tends to l₀ log(1+1/l₀)<1. At exactly the same w the pair (ρ^{1/4},ρ^{3/4}) is in III, faster even in order. A change in r at fixed κ,s changes d and hence (5) as well.
* **Initial mass and reference mass play different roles.** At fixed κ and fixed reference F-mass sb, the binary root and its β are identical across starting policies. But H is proportional to 1/[b^λ(1−b)^{1−λ}]. Thus for b<λ a larger initial competitor mass delays the limiting crossing. Conversely when s=1 and b varies, F changes too. In the small-w limit the leading b^λ cancels between F and the initialization in H. Holding b fixed while varying s cannot substitute for varying b itself.
* **Why B need not have C's early exposure.** At initialization in the matched-r=1 case, the difference in expected y speed for two matched-product arms is −B b Δκ. The instantaneous m speed differs by ρ Δκ b[Ab−B(1−ρ)]. Thus in the honest corner larger κ at matched w initially reduces exposure, even when its limiting crossing is earlier. Here B in formulas denotes the Gram entry, not an arm label.

## 5. First correction for finite rarity [proof, expected flow only]

For **fixed positive** κ,s,r,b in II there is a logarithmic correction to the mean-flow first-hit time. It is not a correction to the expectation of the random hitting time. Let z=ρ exp(DV), t_x=exp(x)/(1+exp(x)), and
$$
 G(x)=(t_x/b)^λ[(1-t_x)/a_0]^{1-λ}.
$$
At ρ=0 with z treated as independent, set m=zG/(1+zG), f=t_x(1−m). Define
$$
 P_x^{\rm flow}(x,z)=A[wb-f(α+κ)]+B m(β-κ),\qquad
 Q(x,z)=G(x)(β-κ)/(1+zG(x)).
$$
Write the first function as W to avoid confusing it with a derivative. Evaluate the following at (x*,0), x*=log(F/(1−F)),
$$
 ξ=-W_z/W_x,\qquad c_2=Q_z+ξQ_x,\qquad
 T_{\rm flow}=T_*-\frac{c_2}{D l^2}\log(1/ρ)+O(1). \tag{7}
$$
The remainder is not uniform as the binary relaxation rate tends to zero.

**Proof.** For ρ positive the exact odds m/(1−m)=zG(x)(a₀/a)^{1−λ}. Thus x' = W+O(ρ), z'=Dz[dρ+z(Q+O(ρ))] uniformly near the binary root. There W_x<0 by strict binary stability (the derivative of the κF term alone is positive). In a bounded time independent of small ρ the trajectory enters a fixed small neighborhood by continuous dependence on the binary flow. It stays there until z reaches a small fixed z₀ by inward drift. The residual x−x*−ξz has a strictly contracting linear coefficient by the mean value theorem and forcing O(ρ+z²) since the linear z term cancels and z'=O(z(ρ+z)). Integration and monotonicity of z give an error O(ρ+z²+exp(−ct)), extending the bound over the initial bounded time by increasing its constant. Hence
$$
 v=dρ+lz+c_2 z^2+O(ρz+z^3+z e^{-ct}).
$$
On this interval v is comparable to ρ+z. In the integral dt=dz/(Dzv), replacing v by dρ+lz gives (5) up to O(1). The linear reciprocal correction is −(c₂/D)∫ z dz/(dρ+lz)², giving (7). The remaining terms integrate to O(1) since z≥ρ, the quadratic reciprocal error is bounded by a constant times the first-order error for the remainders plus an integrable O(1) for z² squared, and ∫exp(−ct) dz/z² is bounded using z'≤K₁ z². Beyond z₀ the deterministic lower bound on f and h until threshold gives m≥c₁z by (3), so the remaining time is bounded. Choose z₀ small enough that threshold cannot precede it. This proves (7).

## 6. Jointly rare competitor and miss [proof]

The copy experiment uses a different b and compares **full against omission**. Here is a limit which retains the initial ratio instead of sending b/ρ to infinity. Take b/ρ→z∈(0,∞), r=1, fixed κ and s, η log(1/ρ)→0. Include O and zero KL. Put
$$
 F_j=\exp(-A U(j)+Bj),\quad M_j=\exp(-B U(j)+Cj),\qquad U(0)=0.
$$
Then
$$
 U'(j)=\frac{z[α_0 F_j+κ(F_j-s)]}{(β_0-κ)M_j+κ},
 \quad ρT\to\mathcal T_z=\int_0^\infty \frac{dj}{(β_0-κ)M_j+κ}. \tag{8}
$$
For O delete only κ(F_j−s) from the numerator. Here j is V, and F_j,M_j are limiting ratios to the initial probabilities. Formula (8) describes a different joint limit from (5).

**Proof.** Localize until threshold at x≤0, exp x≥c b, V≥−1. The upper strip has the former sign. At exp x between cb and 2cb one has m≥c₃ρ c^λ by (3), while the negative contribution to x drift is at worst −C₃cb. Since λ<1 and b/ρ stays bounded, take c small for a strictly positive lower-strip drift comparable from below to f+κb+m+κρ. Both restoration ratios are bounded on the live region. The previous strip estimate applies including to O and κ=0. In particular m≥c₄ρ exp(DV) until stopping.

On bounded V intervals U is bounded above by the lower x barrier since x₀=log b+O(1). For a lower bound, stop at U<−K₁. There is no order-one probability of this exit on any bounded interval of ρt with K₁ sufficiently large. Indeed u≥−κb (for O use α>κb while f≤.5). Before the auxiliary stop both f,m are O_{K₁,j}(ρ) by the exact odds, so the martingale variances summed over bounded ρt are O_{K₁,j}(η). This proves the assertion by the maximal inequality and integration of the drift lower bound. On these compact sets f/b→F_j and m/ρ→M_j as functions of U,V, and the conditional drifts divided by ρ converge to the numerator and denominator of (8). The denominator is positive. The compact Lipschitz integral comparison gives the limit through any fixed j (the limiting V speed is bounded below by c₄ times a positive constant). The stopped Z estimate with m≥c₄ρ exp(DV) bounds the residual scaled time in probability by a tail vanishing with j. This proves (8).

**A sign reversal.** For full s=1 and O, let 0<z≤Bβ₀/(Aα₀), κ>0. At F_j=1 one has M_j=exp(Dj) and
$$
 (\log F_j)'=B-Azα_0/[(β_0-κ)\exp(Dj)+κ]≥0,
$$
strictly for j>0. Thus F_j>1 for j>0 in both solutions by scalar comparison (the boundary U=Bj/A is a strict upper solution there). Full has a strictly larger U derivative at the same U on this side of the boundary. Hence U_full>U_omit and M_full<M_omit, giving **slower** full establishment. The difference vanishes as z↓0. On compact j intervals U tends to zero by continuous dependence, and F_j≥1 implies M_j≥exp(Dj), an integrable reciprocal bound. The common time constant then is log(1+κ/(β₀−κ))/(Cκ). This counterexample applies well below either screened task ratio. It does not imply monotonicity between the two actual ratios.

**Early gap.** In the finite mean flow with the starting policy as reference, the full and omit velocities agree at t=0. Their y gap has second derivative
$$
 (y_{\rm full}-y_{\rm omit})''(0)
 =-κ f'(0)[B(1-b)-Cρ].
$$
This follows by differentiating κ(b−f)[B(1−f)−Cm] along their common initial velocity. Thus smaller b can sharply attenuate the initial contrast even though κ is fixed. This local expansion alone gives no extrapolation to update 600.
