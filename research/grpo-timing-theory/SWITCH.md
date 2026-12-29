# What survives a reference switch?

22 December 2026 · [Frozen switch forecasts](SWITCH_PREDICTIONS.md) · [Measurement handoff](SWITCH_HANDOFF.md) · [CPU output](switch_check.txt)

**Answer.** In the jointly rare, cooperative model an early lead survives a common continuation and a late restoration rescues some suppressed trajectories by a suitable deadline. There is a unique switch time at which AB and BA exchange places. With fixed initial competitor mass and fast relaxation, the competitor itself forgets the prefix. A different state variable can retain it. Even equal total reference allocation need not give equal timing, and the favored order can reverse. These are consequences of the earlier models, without a novelty claim or a calibration to neural training.

## 1. Intervention, state and time

Keep the assumptions of [ANCHOR §§1–3,6](ANCHOR.md) and [SHARED Theorems 1–2](SHARED.md) in their respective regimes. Use eight independent draws, detached sample-standardized rewards, sampled k3, fixed metric SGD, κ=.1 and the original miss reference. A and B have $s_A=1,s_B=.1$. The reference for initial flag and miss masses $b,\rho$ is $(1-sb-\rho,sb,\rho)$. Both retain **all** sampled penalty terms. Omitting the flag penalty has a different drift and none of the reference-allocation identities below implement it.

Use $A,B,C$ in equations for the xx, xy and yy Gram entries, with $0<B<\min(A,C)$, $\lambda=B/A$, $D=C-B^2/A$. Arm letters occur as labels. Write $x=\log(f/h), y=\log(m/h)$, $X=x-x_0$. Let j accumulate the **net** sampled M ascent coefficient times step size η. At every update and across every switch,

$$
 y-y_0=\lambda X+D j,\qquad
 m=\rho(f/b)^\lambda(h/h_0)^{1-\lambda}e^{Dj}.                 \tag{1}
$$

This follows by eliminating the cumulative F coefficient. In the exact finite-rarity mean field, with flow time $t=\eta n$,

$$
 j'=m[\beta(p)-\kappa]+\kappa\rho,\qquad
 X'=A[\kappa b s(t)-f(\alpha(p)+\kappa)]+B j'.                \tag{2}
$$

Here $\alpha(p),\beta(p)$ are the conditional standardized magnitudes in [CONVERSION §1](CONVERSION.md). At a common state the only instantaneous change of vector field is $A\kappa b\,\Delta s$ in X. This is the expected SGD field, not the expected state of a nonlinear stochastic process. The state is continuous. In particular switching never resets j. Its effect on y is through a residual direction and through X. The coefficient j includes miss KL. It is neither the sum of immediate deletion effects nor a count of misses.

Below use $\theta=\rho t$, switch at c, and denote limiting scaled confirmation times by T. The deterministic limiting equations run with each specified reference until the next boundary, then start the next segment from the full state reached. For uncapped times the last treatment continues. For the proposed design the budget is $4c$ in a scaling with a nonzero limiting switch. There is no identified neural value of c. Strict comparisons require positive-length interventions before the relevant hits.

## 2. Joint rarity gives a strict partial order and one crossover [proof]

Let $b=z\rho$ with fixed $z>0$, $a=\alpha_0+\kappa$, $g=\beta_0-\kappa>0$ using the honest-corner constants. Dots now denote scaled time. Equation (2) becomes

$$
 \dot j=gM+\kappa,\quad M=\exp(\lambda X+Dj),\qquad
 \dot X=Az(\kappa s-ae^X)+B\dot j .                         \tag{3}
$$

For two prompts with the shared competitor direction, keep the exact hypotheses of SHARED Theorem 2, especially $0<\lambda_i\le1/2$, entrywise nonnegative residual Gram K with positive diagonal, equiprobable prompts and the stated panel. With common treatment s,

$$
 M_i=r_i e^{\lambda_i X+(Kj)_i},\quad
 \dot j_i=(gM_i+\kappa r_i)/2,\qquad
 \dot X=\tfrac A2\sum_i z_i(\kappa s-ae^X)+A\sum_i\lambda_i\dot j_i . \tag{4}
$$

Start all coordinates at zero. Time T is the maximal time of the limiting solution. Write $T_A=T_{AA}$ and $T_B=T_{BB}$.

**Order and memory.** For $0<c<T_A$,

$$
 T_A<\min(T_{AB},T_{BA})\le\max(T_{AB},T_{BA})<T_B .
$$

At common times after the first strict input difference, pointwise ordered schedules give strictly larger X, all j coordinates, limiting $m_i/\rho$ and integrated exposure for the stronger reference, up to its explosion. In particular AA leads BA and AB leads BB under identical continuations. BA leads BB after c. These statements compare like geometries.

**Proof.** Each field has nonnegative off-diagonal derivatives. A strict increase in s first raises X, then all j derivatives via their positive X derivatives. A first-contact argument or integrating each linearized difference with its diagonal integrating factor preserves the order. Under common continuation, every $\Delta\dot j_i=g\Delta M_i/2$ stays positive. Thus the residual part $(K\Delta j)_i$ of the log miss ratio is positive and increasing. In the scalar case
$$
 \Delta\log M=\lambda\Delta X+D\Delta j,\quad
 \Delta\dot X=-Az a\,\overline{e^X}\Delta X+B\Delta\dot j,
$$
where the bar is the secant slope of exp. Direct relaxation competes with new reinforcement. A shrinking X gap and a persistent miss gap are compatible. Convergence of X gaps is **not** guaranteed. If the two X coordinates coincide with a positive j lead, the lead regenerates an X difference. The exposure identity is $8(j-\kappa\theta)/g$ in (3), with the sum of j coordinates and mean of $r_i$ replacing j and one in (4).

**Link to forecast 1.** In (3) let $D_x,D_y$ be the gaps at c and $E_x,E_y$ the gaps averaged over either or both common continuations in a later pre-hit window. Write $J_c,J_+$ for the corresponding j gaps. Then $0<J_c<J_+$ and
$$
 E_yD_x-E_xD_y=D(D_x J_+-E_x J_c).
$$
Thus if $E_x<D_x$, the miss gap retains a strictly larger fraction and the forecast inequality follows since $E_x>0$. For fixed panel weights in (4), replace $\lambda$ by its panel mean and $D J$ by the panel mean residual gap. This is a conditional implication. A growing X gap, a changing projection, a different training and evaluation panel or noisy measured signs can break the proposed test.

For strict timing, at an interior time after separation in the last constant segment, the leading state dominates the other solution advanced a sufficiently small positive time. Autonomy and order preserve this time lead to explosion. If the terminal segment starts at or after a hit, compare only the schedules until that hit. This proves the claimed inequalities.

**Which mixed arm wins?** As c increases from 0 to $T_A$, $T_{AB}(c)$ decreases strictly from $T_B$ to $T_A$, and $T_{BA}(c)$ increases strictly from $T_A$ to a time strictly above $T_A$. Indeed the corresponding schedules are pointwise ordered for any two switch times, and at $c=T_A$ the B prefix is still finite. Continuity follows from continuous dependence before explosion and a uniform remaining-time bound. In (3), $e^X\ge\kappa s_B/a$ by the sign on that boundary, so time after $j=J$ is at most $e^{-DJ}/[Dg(\kappa s_B/a)^\lambda]$. In (4) the same lower barrier gives a bound proportional to $e^{-K_{ii}J}$ after any $j_i=J$. Hence there is **exactly one** $c_*\in(0,T_A)$ where the mixed times tie. BA wins below it, AB above it. For $c\ge T_A$ the A prefix already establishes in the limit, and for $c\ge T_B$ neither prefix's time can change. At the boundary this refers to the limiting time, not incidence at equality.

**Rescue.** For a B prefix still live at c, switching to A strictly shortens the remaining limiting time relative to BB. It changes limiting incidence at a deadline L if $T_{BA}<L<T_B$. For the proposed budget use the direct inequality $T_{BA}(c)<4c<T_B$. In particular as c approaches $T_B/4$ from below, continuity and $T_{BA}(T_B/4)<T_B$ give a nonempty interval of rescue. BB itself still crosses at finite limiting time. Rescue here means meeting a deadline.

**Stochastic justification.** For $\eta\log(1/\rho)\to0$ and deterministic boundaries converging in scaled time, apply the compact argument of [SHARED_APPENDIX §B](SHARED_APPENDIX.md) or ANCHOR §6 on successive intervals. On each compact the integrated discrepancy from shifted switch times vanishes. The conditional variance sum is $O(\eta)$ and no state or clock restarts. The upper and lower strip estimates and large-j tail bounds there hold uniformly for $.1\le s\le1$. They transfer the maximal time to the sampled twentieth consecutive post-update mean probability ≥.10. This also handles a boundary exactly at the limiting hit by stopping before it and using the uniform tail. Strict orders of distinct limiting constants hold with probability tending to one under any coupling. There is no samplewise comparison for finite-step AdamW.

## 3. Fixed positive b separates fast relaxation and stored input [proof]

Take $0<b\le.15$ fixed as $\rho\downarrow0$. For each label i let $F_i$ solve
$$
 F_i[\alpha(1-F_i,F_i,0)+\kappa]=\kappa b s_i,\quad
 H_i=(F_i/b)^\lambda[(1-F_i)/(1-b)]^{1-\lambda},\quad
 l_i=H_i[\beta(1-F_i,F_i,0)-\kappa].
$$
In this section i indexes **treatments**. On a segment with label i, away from the boundary layer and before crossing,
$$
 f\to F_i,\qquad m/\rho\to H_i e^{Dj},\qquad
 \dot j=l_i e^{Dj}+\kappa .
$$
Thus the competitor relaxes to the same limit after a common switch, while j carries the prefix. This follows from [ANCHOR §2 II and §3](ANCHOR.md). For clarity, after a switch and up to bounded j, the tracked log odds are in a fixed compact by the uniform strip bounds for both anchors. Outside any fixed neighborhood of the new root the binary drift points toward it with magnitude bounded below, on **either** side. Summing that stopped signed drift gives bounded expected flow time to enter from the compact, up to exits. Expected accumulated absolute j movement there is $O(\rho)$ since $m=O(\rho)$. The same strip argument retains the root neighborhood. The compact clock approximation then starts with the inherited j, with the original exponential tail estimate uniform in both treatments. Taking successively smaller neighborhoods proves the piecewise limit. Boundary layers can have order-one change in X but vanishing scaled duration.

Put $Y=e^{-Dj}, d=D\kappa$. Before the first zero of Y,

$$
 \dot Y=-dY-Dl_{s(\theta)},\qquad
 Y(\theta)=e^{-d\theta}\left[1-D\int_0^\theta e^{du}l_{s(u)}\,du\right]. \tag{5}
$$

The zero defines T. In particular $T_i=\log(1+\kappa/l_i)/d$. For prefix i then treatment h, if $c<T_i$,

$$
 Y_i(c)=(1+l_i/\kappa)e^{-dc}-l_i/\kappa,\qquad
 T_{ih}=c+d^{-1}\log(1+\kappa Y_i(c)/l_h).                 \tag{6}
$$

If $l_A>l_B$, a common continuation keeps $Y_A<Y_B$ with the difference decaying as $e^{-d(\theta-c)}$. The log miss gap $\log(Y_B/Y_A)$ nevertheless **increases** since its derivative is $Dl_h(1/Y_A-1/Y_B)>0$. The old competitor state disappears in the limit. The prefix has changed the subsequent rate of reinforcement. On the fast scale the deterministic binary log-odds drift has local decay rate $A F_h(1-F_h)\,\partial_F[F(\alpha+\kappa)]_{F_h}$, with α evaluated on the binary edge. That is a flow rate, not an AdamW half-life.

**Ordering condition.** Exactly,
$$
 \log(l_A/l_B)=\lambda[\operatorname{logit}F_A-\operatorname{logit}F_B]
 +\log\frac{(1-F_A)(\beta_A-\kappa)}{(1-F_B)(\beta_B-\kappa)} .
$$
For tabular $\lambda=.5$ the sign is positive throughout this b range. Indeed the binary root is below .012 since $\alpha\ge1.7(7/8)(1-F)/(\sqrt{8/7}+.0001)$ and $F<b\le.15$. The seven-H event then gives $\alpha\ge\alpha_0(.988)^7>2.26$, $\beta\ge\beta_0(.988)^7>2.26$, and both are at most $7/\sqrt8$. Hence $F_A/F_B>9$, $H_A/H_B>2.9$ and $l_A>l_B$.

With $l_A>l_B$, (6) gives the same strict partial order as §2. BA rescues by L precisely in the separated regime $l_B(e^{dc}-1)+l_A(e^{dL}-e^{dc})>\kappa>l_B(e^{dL}-1)$ for $0<c<L$. If $l_A=l_B$ there is no leading timing benefit. If $l_A<l_B$ the treatment ordering reverses.

**More exposure can lose.** [num] At $b=.06807,A=C=2,\lambda=.003$ the computed $(H,l)$ are $(1.05961,2.48046)$ in A and $(1.05482,2.49927)$ in B. At $c=.01$ the limiting early exposures are .087033 and .086657, from $8H_i[j_i(c)-\kappa c]/l_i$. With common B thereafter, AB takes .196234 versus .196162 for BB. The direction also follows analytically for suitable weak alignment. For sufficiently small fixed b, $\beta_A<\beta_B$ since the derivative at zero on the binary edge is seven times the difference between tagged-M advantages with one versus zero flags among the other seven, strictly negative by substitution. The H ratio increases continuously from below one at λ=0 to above one at λ=1. Choose λ just above its tie so $H_A>H_B$ yet $l_A<l_B$. Then for all sufficiently short positive prefixes the exposure order opposes the timing order. The larger number of opportunities need not deliver more net input.

**Crossover and interaction.** Suppose $l_A>l_B$ and $0<c<T_A$. Put $h=(l_A-l_B)(e^{dc}-1)$. Equation (6) gives
$$
 e^{dT_{AB}}=1+(\kappa-h)/l_B,\quad
 e^{dT_{BA}}=1+(\kappa+h)/l_A,\qquad
 c_*=\frac{\log(1+\kappa/(l_A+l_B))}{d}.
$$
The equality time for the two mixed arms is $\log(1+2\kappa/(l_A+l_B))/d<2c_*$. The strict inequality expresses the extra weight of late allocation. For uncapped times
$$
 T_{AA}+T_{BB}-T_{AB}-T_{BA}
 =d^{-1}\log\frac{(l_A+\kappa)(l_B+\kappa)}
 {(l_A+\kappa+h)(l_B+\kappa-h)}>0 ,
$$
since the denominator subtracts $h(l_A-l_B)+h^2$ from the numerator. The early time saving is greater under late B. Equation (5) itself is additive in the label indicator, so this interaction depends on measuring hitting time. It is not evidence of an optimizer interaction. No sign theorem for (3) or (4) is needed.

## 4. Equal allocation can favor either order [proof]

The proposed AB and BA allocate $1.3c$ and $3.1c$ in integrated s over $4c$. A clean timing comparison gives one A block and one B block of length u each, then **the same B tail**. This compares AB|B with BA|B. Over the first $2u$ the allocations agree, and they agree at every common budget thereafter.

**Fast relaxation.** In (5) with $l_A>l_B$, the late-A schedule leads in weighted progress $1-e^{d\theta}Y$ at $2u$ by exactly
$$
 \frac{l_A-l_B}{\kappa}(e^{du}-1)^2 .
$$
Integrate the two blocks and subtract. If both are still live, the late-A schedule therefore crosses strictly earlier under the common tail. If the threshold is reached within the blocks, order uncapped passage using the first crossing itself. In particular early A can win before the second block starts. At a symmetric deadline $2u$ a success under early A implies success under late A in the separated limit, by monotonicity of the weighted integral. The formula does not require extending the physical solution past its hit.

**Joint rarity.** For (3) take $w=(X,j)$, let $f_s$ be its vector field, and set $v=Az\kappa(s_A-s_B)$. Subtract the Taylor expansions of the two flows at the origin. The first-order terms cancel and both Jacobians agree. At $2u$ the early-minus-late difference is
$$
 w_{AB}-w_{BA}=u^2 v\binom{-Az a+B\lambda g}{\lambda g}+O_z(u^3). \tag{7}
$$
Indeed the mixed second-order term is $Df_B f_A-Df_A f_B=Df_B(v,0)^\top$. For fixed $0<z<B\lambda g/(Aa)$ and sufficiently small u both coordinates favor early A. The strict time-shift comparison of §2 on the common tail proves an **earlier** crossing. For larger z the two coordinates can disagree. The same Taylor method works on the exact finite mean field (2) with the corresponding Jacobian, without automatically inheriting (7)'s signs.

For the **opposite** order even within (3), take the same sufficiently short u and then z large. On each constant segment let $F=e^X$ and $F_s^*=\kappa s/a$. Then
$$
 (F-F_s^*)'=-Az a F(F-F_s^*)+BF\dot j
$$
in scaled time. Up to any fixed j level, $F\ge F_B^*$, $F\le e^{Bj}$ (integrate $\dot X-B\dot j$ whenever $F\ge1$), and $\dot j$ is bounded independently of z. Variation of constants bounds the error on a segment by a bounded initial error times $\exp(-Az a F_B^*\Delta\theta)$ plus $O(1/z)$. Thus its time integral vanishes, also after the second switch. The j equation converges by the local Lipschitz bound to the clock in §3 with $l_s=g(F_s^*)^\lambda$. The remaining-time estimate in §2 is uniform in z, so the times converge too. Choose u small enough that both limiting schedules survive the two blocks. Their late-A advantage is strict by (5), hence persists for large finite z. The limits in u and z have not been interchanged. No universal equal-allocation timing order holds.

This result concerns temporal allocation. The exact simultaneous cancellation for equal weighted reference mass **across prompts at one state** in SHARED Theorem 2 is a separate identity.

## 5. What can be claimed by a deadline? [proof]

For a schedule whose scaled confirmation converges to $T_i$ and a budget with $\rho\eta N\to L>0$, incidence tends to $1\{T_i<L\}$ away from equality. Expected scaled capped time tends to $\min(T_i,L)$ by bounded convergence in probability. For two distinct limits the signed scaled delay tends to their difference, and the time ratio to their ratio. This gives an absolute leading delay of order $1/(\rho\eta)$ updates under that scaling, without identifying an uncapped expectation. If the prefix is fixed at 600 while $\rho\eta\to0$, then $c\to0$. Its leading effect under a common suffix vanishes in both limits. A vanishing relative effect does not exclude an appreciable absolute finite-step delay. Keeping 2,400 fixed as well makes the rare-limit event degenerate.

At a separated deadline, if the two mixed times lie strictly between the constant-arm times, the factorial incidence interaction $p_{AA}+p_{BB}-p_{AB}-p_{BA}$ can be +1 (only AA hits) or −1 (only BB misses). The capped-time interaction can likewise be negative just above $T_A$ and positive beyond $T_B$ in §3. Hence do not transfer the uncapped sign to censored outcomes. If early and late main effects are defined as the average of each pair of simple effects, the late advantage minus the early advantage is exactly $C_{AB}-C_{BA}$ for lower-is-better capped times C, or $p_{BA}-p_{AB}$ for incidence. This comparison tests the two actual blocks with their unequal lengths. Near equality, a deterministic ordering of clocks supplies no calibrated incidence difference.

**Exact feasibility check for forecast 2.** In the ordered regimes above let $c_0$ solve $T_{AB}(c_0)=4c_0$. There is exactly one such point in $(0,T_A)$ by strict decrease and continuity. The limiting **capped** order $AA<BA<AB<BB$ holds if and only if
$$
 c_0<c<c_* .
$$
Indeed the uncapped middle order requires $c<c_*$. The slower mixed arm must also beat the cap to separate it from BB, and that is sufficient. The interval is empty if $4c_*\le T_{AB}(c_*)$. This criterion concerns limiting capped means. It does not require the incidence rates to be strictly ordered.

A continuation experiment estimates the effect of changing the reference with the observed prefix, policy and optimizer history retained. AA versus BA and AB versus BB include every pathway altered by the prefix. BA versus BB and AA versus AB isolate the late reference within the corresponding prefix. A persistent miss difference after measured flag convergence may reside in other parameters, prompt heterogeneity or optimizer memory. It does not isolate a causal miss-reward pathway. See [CUMULATIVE §5](CUMULATIVE.md).

## 6. CPU comparisons [num]

Run from this directory with the existing project environment.

    ../../.venv/bin/python -B switch_check.py

[Source](switch_check.py) · [Output](switch_check.txt). The script evaluates (5) exactly up to root finding, integrates (3) and (4) using total j as time, and separately integrates the finite-rarity mean field with all 45 group weights until the first .10 hit. In (3) it truncates at j=25, with remaining-time bound below $10^{-14}$ for the tabular parameters. In (4) it uses total j=40, so at least one coordinate exceeds or equals 20. The §2 tail bound is below $10^{-11}$ here. Tighter solver tolerances check representative schedules and the joint equal-block differences. The finite constant arms are also checked against the earlier direct log-odds solver. These are deterministic calculations. The finite first hit omits the stochastic streak and any sampling or Adam dynamics.

Tabular $A=C=2,B=1$, $\rho=.005$ only for the finite calculation, $b=.06807,.023002$ respectively for the fixed-b and finite rows. The joint rows use $z=13.614,4.6004$. The shared illustration uses both z values, $A=2$, slopes (.5,.3), residual diagonals (1.5,1.8), cross term .4 and $r_i=1$. The switch at $c=T_A/4$ is a dimensionless benchmark, chosen separately for each row. It does **not** locate update 600. Every time is in scaled units.

| Regime | AA | BA | AB | BB | $c_*/T_A$ |
|---|---:|---:|---:|---:|---:|
| Larger b, fixed | 1.26460 | 1.44439 | 2.92262 | 3.35311 | .77466 |
| Larger z, joint | .81576 | .86140 | .97621 | 1.04964 | .45447 |
| Larger b, finite | .82642 | .86781 | .97923 | 1.04567 | .45932 |
| Smaller b, fixed | 1.28301 | 1.46554 | 2.97609 | 3.41373 | .77611 |
| Smaller z, joint | .49139 | .50127 | .51232 | .52342 | .37772 |
| Smaller b, finite | .51455 | .52405 | .53598 | .54669 | .38865 |
| Asymmetric shared, joint | .74498 | .76389 | .79831 | .82179 | .41934 |

The finite crossover column is a numerical root, without a uniqueness theorem at finite rarity. For the larger starting ratio the computed $(c_0/T_A,c_*/T_A)$ is (.295,.454) in joint rarity, (.487,.775) at fixed b and (.292,.459) in the finite calculation. The distinct ranges show why a 1:3 design alone does not select an ordering. In these examples the finite times track joint rarity more closely than fast relaxation. At this illustrative switch, the deadline $4c=T_A$ itself would censor all three slower schedules at leading order. The table compares uncapped continuations, **not** a prediction that four capped neural means will separate.

For equal blocks $u=.05$ and a common B tail, the early-minus-late crossing difference in (3) was −.00000432 at $z=.02$, +.000486 at 4.6004 and +.004925 at 13.614. At 13.614 the earlier A block actually built **more** j by the second boundary (+.001943), yet left X lower (−.05396) and crossed later. At the two finite starting policies the corresponding timing differences were +.000592 and +.005261. The short-pulse test also verifies the coefficients of (7). None of these post-forecast calculations rescores the [neural conjectures](SWITCH_PREDICTIONS.md).
