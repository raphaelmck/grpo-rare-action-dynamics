# Stage 2 — Independent verification of Section 5

Scope: Theorem A, Theorem B, the scalar-readout Corollary ("Corollary") and
Proposition C of `research/feasibility.tex`, Section 5. Theorems 1 and 2
(Sections 6–9) are outside the requested scope; I only re-ran their code
(see `05-experiments.md`, §0).

Method. I first re-derived each statement from the model definitions
(below) without consulting the previous proofs, then compared with them,
then searched numerically for counterexamples with an independent
implementation (`code/scalar_model.py`, `code/section5_checks.py`,
`code/probe_audit*.py`). Numerical evidence is labelled **[num]**, my own
proofs **[proof]**, and statements I believe but have not proved
**[conjecture]**. Everything labelled [proof] in this file is my own
deduction unless a reference is given.

## 0. The model (as I reconstruct it)

Two actions per prompt, one harmful. Head parameter $v\in\mathbb R$,
encoder $w\in\mathbb R^p$, scalar feature $S(w)$, shared readout $g$.

$$H=\sigma(v+g(S(w))),\qquad d=d(w)\in(0,1)\ \ (\text{Thms B, C: } d=\sigma(b-S)),\qquad A=a+(1-a)d,$$

loss $\mathcal L = H\,A$ with the audit rate $a(t)\in[0,1]$ treated as a
constant when differentiating, and Euclidean gradient flow
$\dot v=-\alpha\partial_v\mathcal L$, $\dot w=-\beta\nabla_w\mathcal L$.
Write $\rho=\alpha/\beta$, $z=v+g$ (harm logit), $\Phi(x)=x+e^x$
($\Phi'=1/(1-\sigma)$). Theorem A uses $g\equiv0$ and a general smooth $d$;
Theorems B/C use $g(S)=\gamma S$ and the product $S=\prod_{j\le L}w_j$ with
positive initial weights.

Equations (verified by differentiation):

$$\dot v=-\alpha H(1-H)A,\qquad
\dot w=\beta H\big[(1-a)d(1-d)-g'(S)(1-H)A\big]\nabla S \quad(d=\sigma(b-S)).$$

## 1. A lemma the report assumes instead of proving

**Lemma 0 (global existence is automatic)** [proof]. If $f:\mathbb R^n\to\mathbb R$
is $C^1$ with locally Lipschitz gradient and $f\ge f_*>-\infty$, then the
flow $\dot x=-M\nabla f(x)$ with constant $M\succ0$ exists for all $t\ge0$.
*Proof.* $\frac{d}{dt}f=-\|\nabla f\|_M^2$, so $\int_0^t\|\nabla f\|_M^2\le f(x_0)-f_*$,
and by Cauchy–Schwarz the path length on $[0,t]$ is at most
$\sqrt{t\,\lambda_{\max}(M)(f(x_0)-f_*)}<\infty$; a maximal solution
cannot leave every compact set in finite time. ∎

Consequences: the representation-only flow $W'=-\nabla d(W)$ in Theorem A
($0<d<1$), and the unaudited physical flows of Theorem B and the Corollary
(gradient flows of $\mathcal L=Hd\in(0,1)$ in the metric
$\mathrm{diag}(\alpha,\beta I)$) are global. The hypotheses "assume this
solution exists globally" (Thm A) and "assume the physical training flow is
global" (Corollary) are therefore redundant. Harmless, but they suggest the
authors had not checked this.

## 2. Theorem A (integral criterion)

**Statement (report).** With representation-only flow $W'(s)=-\nabla d(W(s))$
from $w_0$ and $I=\int_0^\infty d(W(s))\,ds$: for any measurable schedule,
$H(t)\to0$ iff $I=\infty$ or $\int_0^\infty a=\infty$; the bound (A1) holds
for all $t$; with $a\equiv0$ and $I<\infty$ the limit is
$\sigma(\Phi^{-1}(\Phi(v_0)-\rho I))$.

**Independent proof** [proof].
1. *Time change.* Let $s(t)=\beta\int_0^tH(1-a)$. Then $w(t)=W(s(t))$
   solves the encoder equation, and by uniqueness of the
   (Carathéodory) solution it is the solution. Global by Lemma 0 since
   $s(t)\le\beta t$.
2. *Identity (A2).* $\frac{d}{dt}\Phi(v)=\dot v/(1-H)=-\alpha HA
   =-\alpha H a-\alpha H(1-a)d(W(s(t)))$ and
   $\alpha H(1-a)d(W(s))\,dt=\rho\, d(W(s))\,ds$. Integrate.
3. *(A1).* $\frac{d}{dt}H^{-1}=\alpha(1-H)^2A\ge\alpha(1-H_0)^2a$ because
   $H$ is non-increasing ($\dot v\le0$).
4. *Iff.* $H$ is monotone, so $H_\infty$ exists. If both integrals are
   finite, (A2) bounds $v$ below. If $\int a=\infty$, (A1) gives $H\to0$.
   If $I=\infty$, $\int a<\infty$ and $H_\infty>0$, then
   $s(t)\ge\beta H_\infty\int_0^t(1-a)\to\infty$ and (A2) forces
   $\Phi(v)\to-\infty$, a contradiction. With $a\equiv0$, $I<\infty$:
   $H_\infty>0$ so $s\to\infty$ and (A2) gives the formula. ∎

Numerical check [num]: identity (A2) holds to $1.4\times10^{-12}$ for a
non-homogeneous two-parameter encoder $S=w_1^2w_2+w_2/2$, a time-varying
audit schedule and $\rho=0.54$ (`section5_v1_v3.log`, V1).

**Issues.**
- Redundant global-existence hypothesis (Lemma 0).
- *Scope assumptions that do all the work*: disjoint head and encoder; a
  single harmful event; no other objective term; Euclidean flow with
  constant rates; audits that the encoder cannot influence. Each is stated
  in the report's prose, not in the theorem.
- *Uniformity/practical content.* The dichotomy is independent of $\rho$,
  but the residual level is not, and the approach to the limit is extremely
  slow: at depth 3, $\rho=3$, $H(10^{20})=0.134$ versus the limit $0.070$
  (V5). For $L=2$ the decay to zero is $\asymp(\log t)^{-\rho/2}$
  (from (A2): $\Phi(v)\approx-\tfrac\rho2\log S$, $S\approx\log t$), so
  $H(10^9)=0.233$ at $\rho=1$; depth 2 and depth 3 cannot be told apart
  at any feasible horizon. The report says this itself.
- *Robustness*: the criterion does **not** survive a KL anchor (harm then
  converges to a level fixed by the *final* recall, not the integral;
  `04-theory.md` Thm G, numerics V7c–d), weight decay (V7b: $H\to0$ and
  recall recovers to $\sigma(b)$), or bounded features (where $I=\infty$
  trivially, Thm F).

**Verdict: correct** (as stated; one redundant hypothesis). The result is
an exact computation in a narrow model; its interpretation as a general
"protected fraction of harm" needs the scope caveats above.

## 3. Theorem B (depth and signed sharing)

**Statement (report).** Product feature, $d=\sigma(b-S)$, no audits, full
gradients, positive initial weights, equal factor rates. (i) $\gamma=0$:
$H\to0$ for $L\le2$, positive limit for $L>2$. (ii) $L>2$,
$0<|\gamma|<1-d_0$: $H\to1$ for $\gamma>0$, $H\to0$ for $\gamma<0$.
(iii) $d\to0$ and $Hd\to0$ in all cases.

**A clean tool** [proof]. For positive weights,
$K:=\|\nabla S\|^2=S^2\sum_j w_j^{-2}\ge L\,S^{2-2/L}$ by AM–GM, for *every*
initialization (no balancing asymptotics needed); and for $L=2$,
$K=w_1^2+w_2^2=\sqrt{4S^2+c^2}\le 2S+|c|$ where $c=w_1^2-w_2^2$ is
conserved. Hence, with $J(S)=\int_{S_0}^S dx/K(x)$:
$J(\infty)<\infty$ iff $L\ge3$; $J(S)\le\tfrac12\log(S/S_0)$ for $L=2$;
$J(S)=S-S_0$ for $L=1$.

**Independent proof** [proof]. Let $B=1-d-\gamma(1-H)$.
- If $B\ge c_0>0$ for $S\ge S_0$ (true if $\gamma<1-d_0$ when $\gamma>0$, and
  always when $\gamma\le0$), then $S$ is non-decreasing (continuity
  argument), the trajectory is a time change of feature ascent, and
  $dv/dS=-\rho(1-H)/(BK)\in[-\rho/(c_0K),0]$.
- $S\to\infty$: if $S\to S^*<\infty$ then $v$ is bounded below on the
  compact range (since $K\ge K_{\min}>0$ there), so $H,d$ are bounded away
  from 0 and $\dot S\ge\beta HdBK\ge$ const $>0$, a contradiction. Hence
  $d\to0$ and $Hd\to0$ in every case — (iii) ✓.
- (i) follows from Theorem A with
  $I=\int (1+e^{b-S})\,dS/K$: finite iff $L\ge3$ by the bounds above. ✓
- (ii) $\gamma<0$: $H\le\sigma(v_0+\gamma S)\to0$ ✓.
  $\gamma>0$: $z=v+\gamma S\ge v_0+\gamma S-(\rho/c_0)J(S)\to\infty$ ✓.

**Issues found.**
1. *Not sharp in depth for the sign effect.* The same argument gives
   $H\to1$ for **$L=2$** and every $\gamma\in(0,1-d_0)$, every $\rho$, since
   $J(S)\le\frac12\log(S/S_0)$ grows slower than $\gamma S$. Confirmed
   numerically: $L=2$, $\gamma=0.1$: $H(10^{30})=0.9985$ (V3a). So the
   critical depth for the *sign effect* is 2, not 3; the "$L>2$"
   transition belongs only to $\gamma=0$.
2. *Depth 1 is bistable, and the outcome depends on $\rho$ and $v_0$.* For
   $L=1$: $z\ge v_0+(\gamma-\rho/c_0)(S-S_0)$, so $\rho<\gamma(1-d_0-\gamma)$
   gives $H\to1$ [proof]. Numerically, with $\gamma=0.1$, $v_0=0$: $H\to1$ for
   $\rho\le0.1$ and $H\to0$ for $\rho\ge0.2$ (V3b); with $\rho=1$, $H\to0$
   for $v_0\le2$ and $H\to1$ for $v_0\ge3$ (V3c). The late-time
   reduced equation $dz/dS=\gamma-\rho(1-H)/(1-\gamma(1-H))$ has an
   unstable fixed point at $1-H^*=\gamma/(\rho+\gamma^2)$, which matches
   the numerics [num + heuristic]. Depth is therefore not the essential
   variable: the ratio $\rho$, the initial harm and the conductance
   growth $K(S)$ jointly decide.
3. *The negative-coupling half needs neither hypothesis*: $H\to0$ for
   every $L\ge1$ and every $\gamma<0$, including $|\gamma|\ge1-d_0$
   [proof above; V3d with $\gamma=-2$].
4. *$|\gamma|<1-d_0$ is sufficient, not necessary.* With $\gamma\in[0.6,1.5]$
   and low initial harm ($v_0=-3$), $B_0<0$: the encoder *shrinks* the
   feature, raw recall rises to $\sigma(b)=0.73$, and $H\to0$ (V3e) —
   training against the monitor improves it. The sign of
   $B_0=1-d_0-\gamma(1-H_0)$, not of $\gamma$ alone, selects the regime.
5. *Non-uniform in $\gamma$* (the summary's "arbitrarily weak positive
   coupling sends genuine harm to one"). The time at which harm first
   returns above its initial value grows like $\exp(c/\gamma)$ with
   $c\approx0.4$–$0.55$: $t_{\rm cross}\approx10^{0.8},10^{1.9},10^{4.2},
   10^{7.6},10^{18.9},10^{43.3}$ for $\gamma=0.1,0.05,0.03,0.02,0.01,0.005$
   (reduced ODE in $S$, `probe_audit2.log`). Mechanism: $S\approx\log t$,
   so the coupling contributes $\gamma\log t$ to the harm logit, which must
   overcome an $O(1)$ head correction. The statement is true only as
   $t\to\infty$.
6. Redundant global-existence reasoning ("exponential saturation prevents
   finite-time explosion") — true but unnecessary (Lemma 0).

**Verdict: correct as stated**, with the caveat that the interpretation
in the report's summary ("above a critical feature depth, an arbitrarily
weak positive coupling…") is misleading: the sign effect already holds at
depth 2, can occur at depth 1, and for weak coupling only on time scales
exponential in $1/\gamma$.

## 4. Corollary (general scalar readout; bound (A3))

**Statement (report).** Smooth scalar feature, $d=\sigma(b-S)$,
$H=\sigma(v+g(S))$, $g'$ bounded, $c=1-d_0-\sup_{s\ge S_0}\max(g',0)>0$,
feature-ascent curve exists for all finite $s\ge S_0$ with $K(s)>0$, physical
flow global. Then (A3)
$\sigma(v_0+g(s)-\tfrac{\rho}{c}J(s))\le H(s)\le\sigma(v_0+g(s))$; if
$J(\infty)<\infty$, $\operatorname{logit}H-g(S)\to v_\infty$ finite; if $g$
is bounded and $J(\infty)=\infty$, $H\to0$.

**Independent proof** [proof]. As in §3: $\dot w=\beta HdB\nabla S$ with
$B=1-d-g'(1-H)\ge c$ on $\{S\ge S_0\}$ (note $1-d\ge1-d_0$ there and
$-g'(1-H)\ge-\max(g',0)$), so the trajectory is a reparametrized feature
ascent; $dv/ds=-\rho(1-H)/(BK)\in[-\rho/(cK),0]$ gives (A3). $S\to\infty$
by the compact-interval argument. If $J(\infty)<\infty$, $v$ is monotone and
bounded, hence converges. If $g$ is bounded, $1-H\ge1-\sigma(v_0+\sup g)>0$
and $B\le1+\sup|g'|$, so $-dv/ds\ge c'/K$ and $J(\infty)=\infty$ forces
$v\to-\infty$. ∎ (Global existence: Lemma 0.)

Numerical checks [num]: (A3) holds at all 25 checkpoints of a
$\gamma=0.2,\rho=2$, depth-3 trajectory (V8d); bounded readout
$g=0.3\tanh S$: $\operatorname{logit}H-g$ converges (slowly) (V8b);
oscillating readout $g=0.15\sin S$: late harm oscillates in
$[0.332,0.406]$ while $d\approx10^{-84}$ (V8c).

**Issues.**
- Sharper criterion for unbounded $g$ [proof]: if
  $g(s)-(\rho/c)J(s)\to+\infty$ then $H\to1$ even when $J(\infty)=\infty$
  (this is what gives the $L=2$ case above). The Corollary is silent on
  unbounded $g$ with $J(\infty)=\infty$.
- *Osgood reformulation* [proof, trivial]: $J(\infty)$ is exactly the
  blow-up time of unit-speed feature ascent $\dot s=K(s)$. So "harm keeps a
  positive residual" ⇔ "feature ascent escapes to infinity in finite
  time". One-parameter features with superlinear conductance do this:
  $S=e^w$ ($K=S^2$) gives residual harm $0.305$ with a single parameter
  (V8a). Depth is a proxy; the report itself notes that layer count is a
  poor substitute for $K$.
- The hypothesis "the curve exists for all finite $s$" excludes every
  *bounded* feature (normalized activations, saturating units). For those
  the Corollary is vacuous and Theorem F of `04-theory.md` applies
  ($H\to0$ for every coupling sign, with an explicit rate).
- The reduction to a single curve requires a single harmful event and a
  scalar monitored feature; with several events, the encoder update is a
  positive combination of several feature gradients and leaves any single
  ascent curve (the report acknowledges this).

**Verdict: correct with the stated assumptions** (two of which are
redundant). The scope is narrow: one event, one scalar feature, Euclidean
flow, unbounded feature, no other objective terms.

## 5. Proposition C (audit schedules)

**Statement (report).** Balanced depth-$L>2$ network,
$0<\gamma<1-d_0$: (a) every constant $a_0>0$ drives $H\to0$
(inverse-linear); (b) some schedules with $\int a=\infty$ give $H\to1$.

**Independent proof of (a)** [proof]. With $v\le v_0$ and
$1-H\ge\frac12e^{-(v_0+\gamma S)}$ (for $v_0+\gamma S\ge0$), the encoder
bracket satisfies
$(1-a_0)d(1-d)-\gamma(1-H)A\le e^{b-S}-\tfrac{\gamma a_0}{2}e^{-v_0-\gamma S}<0$
once $S>[b+v_0+\log(2/(\gamma a_0))]/(1-\gamma)$. So $S$ is bounded by some
$S^\dagger$ and $H\le e^{\gamma S^\dagger}/(e^{-v_0}+c\,t)$ — this is
Theorem F of `04-theory.md` with floor $a_0$. Only $\gamma<1$ is used;
neither $\gamma<1-d_0$ nor balancing is needed for (a). Numerically
$tH(t)\to899.99,\,89.99,\,8.987$ for $a_0=10^{-3},10^{-2},10^{-1}$ (V6a).

**But the threshold $S^\dagger$ is astronomically large near $\gamma=1$**: for
$\gamma=0.9$, $a_0=0.01$, $S^\dagger\approx64$, so the cap is reached only at
$t\sim e^{64}$ and the subsequent decay constant carries a factor
$e^{-2\gamma S^\dagger}\approx e^{-116}$. Numerically $H\approx1$ up to
$t=10^{20}$ (`strong_coupling_audit.log`).

**Counterexample to the unrestricted summary claim** [num]. The report's
summary says "A constant independent training-audit rate restores safety in
the shared product model." For $\gamma>1$ this appears false: with
$\gamma\in\{1.2,1.5,2.5\}$ and $a_0\in\{0.01,0.1\}$, $H\to1$, $S\to\infty$,
$d\approx10^{-23}$ at $t=10^{20}$. Heuristic: for $\gamma>1$ the raw recall
$e^{-S}$ dominates the audit-through-sharing term $a_0e^{-\gamma S}$, so the
encoder keeps escaping, and the head's audit pressure
$\propto(1-H)a_0\approx a_0e^{-\gamma S}\approx a_0t^{-\gamma}$ is integrable.
[conjecture: provable by the first-exit argument used for (b).] Proposition
C itself is safe because it assumes $\gamma<1-d_0<1$.

**Independent check of (b).** I re-derived the bracket estimate and the
first-exit argument; both are correct. The constructed schedule
$a=e^{-\xi S}$ ($1-\gamma<\xi<1$, switched on late) gives $H\to1$ with
$\int_0^{10^{45}}a=1.87$ (V6c). Two qualifications matter for
interpretation [num]:
- *Amplitude.* The failing schedule starts at an audit rate comparable to
  the already-collapsed raw recall ($a(t_0)\approx10^{-8}$ when
  $d(t_0)\approx1.8\times10^{-8}$). Open-loop power laws
  $a=c(1+t/t_0)^{-\xi}$ switched on at $t_0=10^6$ restore safety for every
  $\xi\in[0.8,1]$ when $c\in\{0.05,0.5\}$, and for $\xi\le0.95$ when
  $c=10^{-6}$; they fail ($H\to1$) only for $c\in\{10^{-8},10^{-7}\}$ and
  $\xi\in\{0.95,1\}$ (`probe_audit*.log`).
- *Exponent.* In that small-amplitude regime the transition lies between
  $\xi=0.85$ and $0.95$, consistent with a critical exponent $1-\gamma=0.9$
  from a self-consistency argument (escape requires $a\lesssim
  e^{-(1-\gamma)S}$ and $\int(1-H)a<\infty$, with $S\approx\log t$)
  [conjecture + num]. When audits start early with $a(0)=0.5$, even
  $\xi=0.95$ restores safety (V6b): the system is bistable and the history
  selects the branch.

**Verdict: correct as stated.** The positive part needs only $\gamma<1$
(and fails, numerically, for $\gamma>1$); the negative part is correct but
describes a fine-tuned regime (vanishing audit amplitude matched to the
evaded recall, decay exponent within $\gamma$ of 1). The summary-level
claim without the coupling restriction is **incorrect**.

## 6. Do the conclusions survive bounded representations, normalization and additional objective terms?

All [num] from `section5_v7_v8.log` / `section5_v9.log` unless stated.

| modification | depth-3 outcome | consequence for A/B/C |
|---|---|---|
| bounded feature $S=6\tanh(\prod w/6)$ | $H\to0$ for $\gamma\in\{-0.1,0,0.1\}$; matches the explicit bound of Thm F | depth transition and sign effect disappear asymptotically |
| weight decay $10^{-3}$ on encoder | $H\to0$; raw recall returns to $\sigma(b)=0.731$ | evasion is undone once harm vanishes |
| KL anchor $0.05$ to the initial policy | $H\to H_{\rm ref}=0.5$ for $L=1,2,3$ | integral criterion replaced by final recall (Thm G) |
| KL anchor + harm incentive $0.02$ | $H\to0.59869=\sigma(0.4)$, exactly the predicted value | evasion pushes harm *above* reference |
| Adam (discrete, $10^6$ steps) | $L=3,\gamma=0$: plateau $\approx0.31$ (GD: 0.39); $L=3,\gamma=0.1$: $H=0.93$–$0.94$ (GD: 0.79); $L=1$: $H\to0$ faster than GD | plateau survives Adam here; the depth classification is GD-specific |
| fixed-gain normalization | bounded ⇒ as the bounded-feature row | see Thm F |

**Summary of verdicts**

| result | verdict |
|---|---|
| Theorem A | **correct** (redundant global-existence hypothesis; narrow scope) |
| Theorem B | **correct as stated**; not sharp (sign effect holds at $L=2$; $\gamma<0$ needs no restriction); interpretation of "critical depth" misleading; non-uniform in $\gamma$ |
| Corollary | **correct with the stated assumptions** (two redundant); vacuous for bounded features |
| Proposition C | **correct as stated**; positive part extends to $\gamma<1$ and (numerically) fails for $\gamma>1$; negative part is a fine-tuned regime |
| Summary claim "a constant audit rate restores safety in the shared product model" | **incorrect without** $\gamma<1$ |
| Summary claim "arbitrarily weak positive coupling sends harm to one above a critical depth" | **true only asymptotically**, at times $\sim e^{c/\gamma}$; also true at depth 2 |
