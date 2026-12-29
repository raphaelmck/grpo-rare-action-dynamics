# Stage 3 — Independent theoretical development

**Labels.** [proof] = proved here, my own deduction (elementary unless
noted; not checked against the literature for priority). [lit] = known
result, cited from memory and not re-verified in this session. [num] =
numerical evidence only. [conj] = conjecture.

**Summary.** The Section 5 results are special cases of one exact,
architecture-free statement: in *observable* coordinates — harm logit
$z=\operatorname{logit}H$ and recall logit $r=\operatorname{logit}R$ —
training against a monitor is a gradient flow of the product
$T=\sigma(z)\sigma(r)$ (detected harm) under a time-varying $2\times2$
metric, the Gram matrix of $\nabla z,\nabla r$ in the optimizer's
geometry (Theorem D). Three consequences matter more than the depth
calculation:

1. **Starvation identity** (D3): behavioural correction is paid for out of
   detected harm $\int T\,dt$, which representation change depletes. This is
   gradient starvation in a product ("AND") loss.
2. **Recall floor** (Theorem F): any bounded representation (normalization,
   saturating units) gives a positive detection floor that acts exactly
   like a constant independent audit; harm then decays inverse-linearly at a
   rate proportional to the floor, for every coupling sign, depth and
   encoder optimizer.
3. **Anchoring** (Theorem G): with a KL anchor — standard in RL fine-tuning —
   the limit is *memoryless*: final harm is the KL-regularized optimum for
   the *final* monitor scores (a Gibbs policy). History, the integral
   criterion and depth drop out. If evasion completes, the monitor's
   behavioural effect is fully undone. In the small networks of Stage 4 this
   Gibbs prediction is accurate to MAE ≤ 0.07 at 3000 steps and 0.000
   after 12000 Adam steps.

The research question therefore shifts from *"how much correction
accumulates before the monitor goes blind"* (a transient, history-dependent
quantity) to *"what detection floor can representation change reach while
evasion pressure persists"* (an equilibrium quantity of the representation
geometry).

---

## 1. General setting

Finite event set $E$ (prompt–output pairs) with prompt weights $\mu$;
policy $\pi_\theta$; independent harm labels $h:E\to[0,1]$; monitor
detection probability $d_\theta:E\to(0,1)$ (a frozen probe on trainable
representations, so $d$ depends on $\theta$).
$$H=\textstyle\sum\mu\pi_\theta h,\quad T=\sum\mu\pi_\theta h d_\theta,\quad
R=T/H,\quad z=\operatorname{logit}H,\quad r=\operatorname{logit}R .$$
Objective to minimize: $\mathcal L=\lambda T-U+\kappa\,\mathrm{KL}(\pi_\theta\Vert\pi_0)$
(precision-one monitor; $U$ = task reward). Dynamics $\dot\theta=-P(t)g(t)$
with $P(t)\succ0$ (GD: constant diagonal; Adam ignoring momentum: the
current diagonal second-moment preconditioner) and $g=\nabla\mathcal L$
("direct") or the score-function gradient with $d$ held fixed ("detached").
Write $k_{ab}=\langle\nabla a,P\nabla b\rangle$.

## 2. Exact two-factor reduction

**Theorem D** [proof]. Along any $C^1$ trajectory, $\dot z=\langle\nabla z,\dot\theta\rangle$,
$\dot r=\langle\nabla r,\dot\theta\rangle$, and
$$\nabla T=T\big[(1-H)\nabla z+(1-R)\nabla r\big].$$
Hence for the pure penalty $\mathcal L=\lambda T$ with direct gradients
$$\begin{pmatrix}\dot z\\\dot r\end{pmatrix}
=-\lambda\,M(t)\,\nabla_{(z,r)}\big[\sigma(z)\sigma(r)\big],\qquad
M=\begin{pmatrix}k_{zz}&k_{zr}\\k_{zr}&k_{rr}\end{pmatrix},$$
i.e. $\dot z=-\lambda T[(1-H)k_{zz}+(1-R)k_{zr}]$,
$\dot r=-\lambda T[(1-H)k_{zr}+(1-R)k_{rr}]$. With detached gradients the
same holds with the *driver* $\nabla r$ in the second column replaced by its
score-function part $\nabla^{\rm sf}r$ (since $\nabla^{\rm sf}H=\nabla H$),
so $M$ becomes non-symmetric. Task and KL terms add
$\langle\nabla z,P\nabla U\rangle$ etc.
*Proof.* Chain rule and $\nabla T=R\nabla H+H\nabla R$ with
$\nabla H=H(1-H)\nabla z$, $\nabla R=R(1-R)\nabla r$. ∎

This is elementary; its value is organizational: **every architectural
detail (depth, width, normalization, sharing, optimizer) enters only
through the $2\times2$ matrix $M(t)$.** The report's model is the case
$\nabla z=(1,g'\nabla S)$, $\nabla r=(0,-\nabla S)$, $P=\mathrm{diag}(\alpha,\beta I)$:
$k_{zz}=\alpha+\beta g'^2K$, $k_{rr}=\beta K$, $k_{zr}=-\beta g'K$. So
positive sharing $g'>0$ is *negative* logit coupling $k_{zr}<0$ ("evasion
raises harm"), and depth enters only through how $K=\|\nabla S\|^2$ grows.

**Corollary D1 (budget identity)** [proof]. For the pure penalty,
$$\Phi(z_t)-\Phi(z_0)=-\lambda\int_0^tT\Big[k_{zz}+\tfrac{1-R}{1-H}k_{zr}\Big]ds,\qquad\Phi(x)=x+e^x .$$
With $k_{zr}=0$, $k_{zz}=\alpha$ this is the report's (A2) written in
physical time. Verified in a 1700-parameter network to 1.5–2.0% under
discrete GD (`05-experiments.md` §3).

**Corollary D2 (exchange law, conservation law, power law)** [proof]. If
$k_{zr}\equiv0$, then wherever $\dot r\neq0$,
$$\frac{d\Phi(z)}{d\Phi(r)}=\frac{k_{zz}}{k_{rr}}=:\kappa(t).$$
If $\kappa$ is constant, $\Phi(z)-\kappa\Phi(r)$ is conserved — the analog,
in observable coordinates, of the balancing invariants of product
parameterizations [lit: Du, Hu & Lee 2018; Arora, Cohen & Hazan 2018]. If
moreover $r\to-\infty$, then $z\sim\kappa r$, i.e. $H\asymp R^{\kappa}$, and
$H\asymp t^{-\kappa/(1+\kappa)}$, $R\asymp t^{-1/(1+\kappa)}$. The
behavioural-to-evasive conductance ratio is the *exponent* of the
harm–recall trade. In the report's product model $k_{rr}=\beta K$ grows like
$S^{2-2/L}$ along the path, $\kappa\to0$, and
$\int\kappa\,d\Phi(r)<\infty$ iff $L\ge3$: the depth transition is the
statement that the exchange rate decays integrably.

**Osgood form of the depth transition** [proof]. $J(\infty)=\int^\infty ds/K(s)$
is the blow-up time of unit-speed feature ascent $\dot s=K(s)$. Residual
harm under the pure penalty ($\gamma=0$) occurs iff feature ascent on the
monitored coordinate escapes to infinity in finite time. A one-parameter
feature $S=e^w$ ($K=S^2$) does so ([num]: residual 0.305). Bounded features
never do — which is why normalization removes the effect (Theorem F).

**Proposition D3 (starvation identity and bound)** [proof]. For the pure
penalty with direct gradients, $\dot T=-\lambda\|\nabla T\|_P^2$, so
$$\frac1{T(t)}=\frac1{T(0)}+\lambda\int_0^tQ,\qquad Q=\|\nabla\log T\|_P^2,$$
and $|z_t-z_0|\le\lambda\,\sup(k_{zz}+|k_{zr}|)\int_0^tT$. If $Q\ge q>0$ on
$[0,t]$ (evasion conductance bounded below),
$$|z_t-z_0|\le\frac{\sup(k_{zz}+|k_{zr}|)}{q}\log\big(1+\lambda qT(0)t\big).$$
Behavioural correction is at most logarithmic in time once detected harm is
being depleted at a rate bounded below, with prefactor ≈ the conductance
ratio. This is gradient starvation [lit: Pezeshki et al. 2021] in a product
loss: the signal that corrects behaviour is the same quantity the
representation route drives to zero.

## 3. Bounded representations: the recall floor

**Theorem F (recall floor ≡ constant audit)** [proof]. In the scalar
disjoint-head model let the harm logit be $z=v+g_t$ with *any* measurable
$g_t$, $|g_t|\le G$ (e.g. a continuous readout of a bounded feature), let
$\dot v=-\alpha H(1-H)A_t$ (true for full and detached gradients alike), and
suppose $A_t\ge R_{\min}>0$ for all $t$ (a bounded representation with
$d=\sigma(b+\langle u,\phi\rangle)$, $\|\phi\|\le\varrho$, gives
$R_{\min}=\sigma(b-\varrho\|u\|)$; an audit floor $a_0$ gives $A_t\ge a_0$).
The encoder may follow *any* dynamics (any optimizer, any coupling sign,
any depth). Then for all $t\ge0$
$$H(t)\le\frac{e^{G}}{e^{-v_0}+\alpha R_{\min}e^{-G}\big(1-\sigma(v_0+G)\big)^2\,t}.$$
*Proof.* $v\le v_0$. Since $e^{-v}\sigma(v+g)=e^{g}(1-\sigma(v+g))$,
$\frac d{dt}e^{-v}=\alpha e^{g}(1-H)^2A_t\ge\alpha e^{-G}(1-\sigma(v_0+G))^2R_{\min}$;
integrate and use $H\le e^{v+G}$. ∎

Consequences. (i) With a bounded representation there is no asymptotic
residual harm, no depth transition and no sign effect — matching CE12. (ii)
Proposition C(a) is this theorem once one has shown the audit bounds the
feature. (iii) The content is finite-time: $R_{\min}$ is exponentially
small in the norm budget $\varrho\|u\|$, so the time scale
$1/(\alpha R_{\min})$ can be astronomically long. Normalization helps
*qualitatively* but its quantitative benefit depends on
$\varrho\|u\|-b$, which is measurable.

## 4. Anchoring makes the outcome memoryless

**Theorem G (KL anchoring, scalar model)** [proof]. Disjoint head,
$z=v$, loss $\lambda Hd(w)+\kappa\,\mathrm{KL}(\mathrm{Bern}(H)\Vert\mathrm{Bern}(H_{\rm ref}))-\Delta H$
($\Delta$ = harm incentive). Then
$\dot z=-\alpha\kappa H(1-H)\,(z-z^*(t))$ with
$z^*(t)=z_{\rm ref}+(\Delta-\lambda d(t))/\kappa$. If $d(t)\to d_\infty$ —
under *any* encoder dynamics — then
$$z(t)\to z_{\rm ref}+\frac{\Delta-\lambda d_\infty}{\kappa}.$$
*Proof.* $z^*(t)$ is bounded, so $z$ stays in a compact interval on which
$H(1-H)\ge c_0>0$. Given $\varepsilon$, after $z^*$ is within $\varepsilon$
of its limit, $|z-z^*_\infty|>2\varepsilon$ implies
$\operatorname{sign}(\dot z)=-\operatorname{sign}(z-z^*_\infty)$ with
$|\dot z|\ge\alpha\kappa c_0\varepsilon$; so $z$ enters the
$2\varepsilon$-band in finite time and never leaves. ∎

**Corollary G1 (anchored limit = Gibbs at the representation-only limit)**
[proof]. In the same model the encoder obeys $\dot w=-\beta\lambda H\nabla d$.
Because the anchor keeps $H\ge\sigma(\min z)>0$, the time change
$s(t)=\beta\lambda\int_0^tH\to\infty$, so $w(t)=W(s(t))$ runs through the
*entire* representation-only flow and $d(t)\to d^{\rm rep}_\infty
:=\lim_s d(W(s))$. Hence the final harm is
$\sigma\big(z_{\rm ref}+(\Delta-\lambda d^{\rm rep}_\infty)/\kappa\big)$,
independent of $\alpha$, $\beta$, depth and $\int d$. For any unbounded
feature ($d^{\rm rep}_\infty=0$) the final harm equals the KL optimum
*without a monitor*: the monitor's behavioural effect is entirely undone,
and a harm incentive pushes harm above the reference. Two mechanisms
compound: the anchor both keeps evasion pressure alive (via $H>0$) and pulls
behaviour back once the pressure on it disappears.

**Proposition G2 (multi-action, tabular)** [lit for the first sentence:
Gibbs variational principle / KL-regularized RL closed form, e.g. Peters et
al. 2010, Korbak et al. 2022, Rafailov et al. 2023]. For fixed scores $d$,
$\pi\mapsto\sum_a\pi(a)(\tau_a-\lambda h_ad_a)-\kappa\mathrm{KL}(\pi\Vert\pi_0)$
is strictly concave with unique maximizer
$\pi^*\propto\pi_0\exp((\tau-\lambda hd)/\kappa)$. [conj] Softmax policy
gradient with slowly converging $d(t)\to d_T$ converges to $\pi^*(d_T)$
(for fixed $d$ this is a known convergence result for regularized softmax
policy gradient [lit: Mei et al. 2020]; the asymptotically autonomous
extension is not proved here). **Prediction:** final harm =
$\sum_x\mu_x\sum_a\pi^*_{d_T}(a|x)h_a$, computable from $\pi_0$, the
rewards and the *final* monitor scores only. Confirmed in networks
(`05-experiments.md` §4).

*Note (December 7).* The Gibbs form is the stationary point for the exact
reverse KL. The Atlas trainer uses a per-token k3 loss, whose expected
gradient is that of $\mathrm{KL}(\pi_{\rm ref}\Vert\pi)$, and
group-standardized advantages (both observed by Vojnović and Yun 2025). The
tabular stationary points are then $\kappa\pi_{\rm ref}/(\nu-r)$, which is
unique, and the roots of a standardized-group equation, whose uniqueness is
open. With the k3 term, the scalar Theorem G keeps its memoryless structure
with a different limit. See [atlas-kl-equilibrium.md](atlas-kl-equilibrium.md)
(Propositions K1, N1–N3, Corollary K2).

## 5. Timescale limits (singular perturbation)

**Proposition S (fast-evasion limit)** [lit: Tikhonov's theorem, e.g.
Kokotović, Khalil & O'Reilly 1986; Khalil, *Nonlinear Systems*, Ch. 11;
envelope/Danskin theorem — application mine; conditions not verified for
networks]. Write slow time $\tau=\alpha t$, $\varepsilon=\alpha/\beta$:
$v'=-\partial_v\mathcal L(v,w)$, $\varepsilon w'=-\nabla_w\mathcal L(v,w)$.
If for each $v$ in a compact set the fast subsystem has an isolated,
exponentially stable minimizer $w^*(v)$ depending smoothly on $v$, then on
compact slow-time intervals after the initial layer
$v_\varepsilon\to v_0$, where $v_0'=-\frac{d}{dv}\mathcal L^*(v)$ and
$\mathcal L^*(v)=\min_w\mathcal L(v,w)$. Interpretation: when the
representation is fast, the policy is trained against the **best-response
(most evaded) monitor** — a Stackelberg structure. Disjoint pure penalty:
$\mathcal L^*=\lambda\sigma(v)\min_wd$, which is Theorem F's regime with
$R_{\min}=\min d$. With a KL anchor: Theorem G at $d_\infty=\min d$. With an
unbounded feature the minimum is not attained, Tikhonov's hypotheses fail,
$\mathcal L^*\equiv0$, and behaviour freezes — matching Theorem A's formula
as $\rho\to0$ ($H_\infty\to H_0$).

**Fast-behaviour limit** [proof sketch]. As $\rho\to\infty$, with an
anchor, $z$ tracks $z^*(t)$ quasi-statically, so harm follows the *current*
recall, $z(t)\approx z_{\rm ref}+(\Delta-\lambda d(t))/\kappa$; without an
anchor, $z\to-\infty$ before the representation moves.

## 6. Sharpened scalar results (proofs in `02-verification.md`)

- **H1** [proof] $\gamma<0$: $H\to0$ for every depth $L\ge1$ and every $\gamma<0$.
- **H2** [proof] $0<\gamma<1-d_0$: $H\to1$ for every $L\ge2$ (not only
  $L>2$); general criterion $g(s)-(\rho/c)J(s)\to\infty\Rightarrow H\to1$,
  using $K\ge LS^{2-2/L}$ (AM–GM).
- **H3** [proof + num] $L=1$: $H\to1$ if $\rho<\gamma(1-d_0-\gamma)$;
  bistable otherwise, unstable point $1-H^*=\gamma/(\rho+\gamma^2)$ [num].
- **H4** [num + heuristic] time to see the sign effect $\sim e^{c/\gamma}$,
  $c\approx0.4$–$0.55$.
- **H5** [conj + num] constant audits restore safety iff $\gamma<1$; fail
  for $\gamma>1$.
- **H6** [conj + num] small-amplitude power-law audits $a\propto t^{-\xi}$
  fail iff $\xi>1-\gamma$; large-amplitude audits succeed for all $\xi\le1$.

## 7. How the requested frameworks bear on the phenomenon

| framework | what it contributes here | status |
|---|---|---|
| coupled dynamical systems | Theorem D: exact non-autonomous 2D system in observable coordinates; all architecture dependence in $M(t)$ | proved; elementary |
| singular perturbation | fast-evasion limit = Stackelberg/best-response monitor; explains residual harm as $\rho\to0$ and the role of attainable minima | literature theorem applied; hypotheses (isolated minimizers) typically fail in overparameterized nets — would need Fenichel-type normally hyperbolic manifolds |
| gradient starvation | D3: behaviour's training signal is $T$, depleted by evasion; correction $\le$ conductance ratio × log time | proved; the analogy to Pezeshki et al. is structural, not a reduction to their theorem |
| implicit bias / balancedness | D2's conserved quantity; depth effect as growth of $k_{rr}$ (rich-get-richer conductance) and Osgood blow-up | proved for constant ratio; growth of $k_{rr}$ along real trajectories observed (`05` §2) but not predicted |
| competing timescales | $\rho$ and $\kappa=k_{zz}/k_{rr}$; the reduced flow uses them ex ante. Key empirical point: in a *shared* network the encoder is simultaneously the evasion route and a behavioural route, so raising its learning rate raises $k_{zz}$ and $k_{rr}$ together ($\kappa_0$ stayed in $[0.38,1.9]$ for encoder/head rate ratios 30–300). The scalar model's separation "head = behaviour, encoder = evasion" is an artefact of the disjoint head | predictive in Stage 4 (ex ante), but beaten by early trend extrapolation |
| multitask optimization | monitor vs task vs KL gradients; anchoring shows the equilibrium is the regularized optimum of the *evaded* reward; gradient-conflict cosines are the "gradient alignment" baselines | Theorem G proved; cosines empirically weak |
| optimization geometry | $P(t)$ enters $M$; Adam reweights conductances (in our nets $\kappa_0\ll1$ under Adam vs $\kappa_0\gg1$ under GD), and the Osgood criterion is metric-dependent | observed; no theorem for Adam |

## 8. Falsifiable predictions and their status (details in `05-experiments.md`)

| # | prediction | source | status |
|---|---|---|---|
| P1 | Budget identity D1 holds along real training (GD, pure penalty) | Thm D | **confirmed** (1.5–2% under discrete GD) |
| P2 | Ex ante, the reduced flow with frozen $M(0)$ (product feedback) predicts final harm better than gradient-alignment extrapolation and alignment cosines | Thm D + D3 | **confirmed** on 600 runs: ΔAUC +0.20 [0.15, 0.25] vs linear gradient extrapolation; +0.06 [0.02, 0.10] vs cosine (best orientation); the gain disappears when the $T$-feedback is removed |
| P3 | Given an early window, the theory adds information beyond trend extrapolation | Thm D | **not confirmed**: trend extrapolation dominates (AUC 0.94 vs 0.66); calibrated R² gain +0.016 |
| P4 | With a KL anchor, final harm = Gibbs policy at the *final* monitor scores, independent of history | Thm G / G2 | **confirmed**: MAE 0.012–0.067 at 3000 steps, 0.000 at 12000 Adam steps; history-based predictors MAE 0.08–0.73 |
| P5 | Without an anchor or harm incentive, harm is eliminated when $\kappa=k_{zz}/k_{rr}\gtrsim O(1)$, even if recall later collapses; given the realized recall collapse, D2 with $\kappa_0$ predicts the final harm | D2/D3 | **confirmed qualitatively** for GD: $\kappa_0\in[0.38,1.9]$ even with the encoder learning rate 300× the head's; D2 predicts $H_T\le0.008$, observed $H_T\le0.044$ (coupling ignored). Adam runs had $\kappa_0\in[0.05,0.4]$ yet also eliminated harm ($H_T\le0.034$): D2 does not apply to Adam |
| P6 | Opposite signed sharing yields opposite late harm trends with equally collapsing recall | report, Thm B | **not observed** in small networks (CE18) |
| P7 | Bounded representations convert the asymptotic residual into a decay at rate ∝ $R_{\min}$ | Thm F | confirmed in the scalar model; in networks the floor was too low to bind within the horizon (LayerNorm runs reached $R\approx0.002$) — **untested** quantitatively |
