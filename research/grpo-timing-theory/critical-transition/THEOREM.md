# The stochastic transition from emergence to suppression

28 December 2026 · [Proofs](PROOFS.md) · [Prior work](PRIOR_ART.md) · [Validation](VALIDATION.md) · [Assessment](ASSESSMENT.md)

[proof] Results below are derived in this investigation. The law at exact equality was derived earlier in [generality §4](../generality/PROOFS.md). The random series and the independent birth-process representation are classical [lit]. We make no claim of priority for the polynomial exponent, the threshold, the random series, or the urn construction.

**Answer.** For a fixed step, a slope excess of order initial rarity is exactly where the limiting probability of ever reaching the threshold ranges between zero and one. The law compares a random required amount of reinforcement with a finite available amount. When the step also vanishes there is a narrower Gaussian transition. Its center is determined by the full finite-rarity gradient field. Replacing this field by the lone-outlier approximation can predict the wrong side of the transition.

## Model and constants

Use the zero-penalty three-action affine softmax, one prompt. Initially $(h,f,m)=(1-b-\rho,b,\rho)$ with $0<b<1$ fixed and $\rho\downarrow0$. Rewards satisfy $R_F<R_H<R_M$ with fixed gaps. Each step draws G iid actions on policy, fixed $G\ge2$. Center rewards and either use no further scaling or divide by sample SD plus a fixed nonnegative offset, with all equal groups assigned zero. Take one detached ascent step of size η, averaging over G. There is no momentum, clipping, reuse or other update. The result also allows fixed count-dependent positive scales on mixed groups.

Let $x=\log(f/h), y=\log(m/h)$. Their contrast Gram is $(A,B;B,C)$ with A,C fixed, $C>A>0$, $B=A(1+\delta)$, $\delta\to0$, hence positive definite eventually. Let $g_F,g_M$ be the two extreme logit-gradient entries, the respective sums of centered scaled advantages divided by G. Define
$$
 U=\sum -\eta A g_F,\quad V=\sum\eta C g_M,\quad
 r=B/C,\quad d=1-r,\quad d_0=1-A/C .
$$
They give $x=x_0-U+rV$, $y=y_0-(1+\delta)U+V$ and exactly
$$
 m/f=(\rho/b)e^{-\delta U+dV}.
$$
Write $a\eta$ for the U jump on one F among incumbents, $v\eta$ for the analogous V jump on one M. For sample SD with offset ε,
$$
 a=A\frac{G-1}{G^2}\frac{R_H-R_F}{(R_H-R_F)/\sqrt G+\epsilon},
 \qquad
 v=C\frac{G-1}{G^2}\frac{R_M-R_H}{(R_M-R_H)/\sqrt G+\epsilon}.
$$
Replace the denominators by one for raw centering. Use rate time $T=\eta\inf\{n:m_n\ge p_*\}$ with any fixed $0<p_*<1$, infinite if never hit. Establishment here means this first crossing or a fixed-length confirmation under the jump margin in the proofs. No assertion about permanent convergence after a hit.

## Theorem 1. One clock for all approaching slopes [proof]

Fix $0<\eta<\infty$. Define
$$
 S_\rho(u)=\rho\int_0^u e^{-\delta w}\,dw,\quad
 q=e^{-d_0 v\eta},\qquad
 Z_\eta=b a\eta\sum_{j=0}^\infty q^j E_j,\quad E_j\ {\rm iid\ Exp}(1).
$$
For any deterministic budget $t_\rho$, **including infinity**, if $S_\rho(\log(1+t_\rho))\to s\in[0,\infty]$, then
$$
 \boxed{\quad \Pr(T\le t_\rho,\ T<\infty)\longrightarrow \Pr(Z_\eta<s).\quad} \tag{1}
$$
This budget form handles success and permanent failure separately. Weak convergence of a rescaled time alone would not prove the probability of never hitting.

If $\delta/\rho\to c$ finite, define $L_c(z)=(1-e^{-cz})/c$ for $c\ne0$, $L_0(z)=z$. On the extended half-line
$$
 \rho\log(1+T)\Rightarrow
 \begin{cases}
 -\log(1-cZ_\eta)/c & c\ne0,\ c Z_\eta<1,\\
 Z_\eta & c=0,\\
 +\infty & c Z_\eta\ge1.
 \end{cases}
$$
The limiting probability of success is 1 for $c\le0$ and $F_\eta(1/c)$ for $c>0$, where $F_\eta$ is the CDF of $Z_\eta$. In particular the entire mass at infinity equals limiting failure probability. At any finite scaled budget z the incidence is $F_\eta(L_c(z))$. For $c>0$ the chance to see at least one mixed winner group tends to $1-\exp[-1/(c b a\eta)]$, strictly larger than the establishment probability. See the first-event argument in the proof.

Analytically, for $x>0$, $(q;q)_j=\prod_{i=1}^j(1-q^i)$,
$$
 1-F_\eta(x)=\sum_{j\ge0}
 \frac{(-1)^j q^{j(j+1)/2}\exp[-x/(b a\eta q^j)]}{(q;q)_j(q;q)_\infty}.
$$
The Laplace transform is $\prod_{j\ge0}(1+t b a\eta q^j)^{-1}$. These formulas are classical [lit]. Avoid direct alternating sums in ordinary precision when q is near one.

**Width and matching.** The total available S is $\rho/\delta$ for positive δ and infinite otherwise. It follows that $\delta/\rho\to+\infty$ forces limiting failure, whereas $\delta/\rho\to0$ gives the critical law. For $e=-\delta\downarrow0$ with $e/\rho\to\infty$,
$$
 e\log(1+T)-\log(e/\rho)\Rightarrow\log Z_\eta
$$
by (1). This recovers the approaching polynomial side with its necessary e-dependent factor. Fixed negative δ lies outside this triangular limit. The earlier order theorem there yields exponent $1/|\delta|$ and does not imply the above continuous limit at fixed nonzero mesh.

## Theorem 2. Vanishing steps and the inner transition [proof]

Let $\eta\to0$ jointly with rarity. In (1) replace $Z_\eta$ by $P=ba/(d_0v)$ whenever $s\ne P$. Thus $c_*=1/P$ separates asymptotic success from failure for finite c away from equality. Below $c_*$ the scaled log time converges to $L_c^{-1}(P)$. At and above $c_*$ it diverges in probability. **At equality this leaves eventual success undecided.**

For $\delta/\rho\to c_*$ there is an exact deterministic centering for the transition. Set
$$
 \alpha(f,m)=E[-A g_F]/f,\quad \beta(f,m)=E[Cg_M]/m,\quad
 R(f,m)=\beta/\alpha,\quad R_0=v/a.
$$
Use polynomial continuation for the rates, with $\alpha_0=Ga,\ \beta_0=Gv$. At $(u,z)$ obtain f,m from the log odds above by setting $U=u,\ V=-\log z/d$ (allow either sign for this auxiliary V). Define the positive function l by
$$
 l(u)=\frac{d\rho}{b}\int_u^\infty e^{-\delta w}R(f(w,l(w)),m(w,l(w)))\,dw . \tag{2}
$$
Take the unique solution uniformly comparable to $e^{-\delta u}$ given in the proof. This curve separates the two outcomes of the deterministic mean flow near the boundary. Define
$$
 \sigma^2=d_0v/2,\qquad z_\rho=\frac{l(0)-1}{\sigma\sqrt\eta},
 \qquad \omega=1-\frac{r\delta}{d}.
$$
If $z_\rho\to z$ in the extended real line, then
$$
 \boxed{\Pr(T<\infty)\to\Phi(z).} \tag{3}
$$
For finite z and $N\sim\mathcal N(0,1)$ the following convergence is joint, taking the exponential to be zero at infinity:
$$
 \left(\mathbf1_{\{T<\infty\}},\
 \frac{\exp[-(\delta/\omega)\log(1+T)]}{\sigma\sqrt\eta}\right)
 \ \Rightarrow\
 \left(\mathbf1_{\{N<z\}},\ (z-N)_+\right). \tag{4}
$$
The factor ω retains the effect of winner reinforcement on the competing logit even for extremely small steps. Equations (2)–(4) impose no restriction on the relative speed of the two limits.

**Where to center.** For $c_\rho=\delta/\rho\to c_*$, let
$$
 f_b(u)=\frac{be^{-u}}{1-b+be^{-u}},\qquad
 I_b=\int_0^\infty [R(f_b(u),0)/R_0-1]\,du .
$$
Then
$$
 l(0)=\frac{c_*}{c_\rho}+\rho K+o(\rho),
 \quad K=c_* I_b-\frac{A v}{C b a}.
$$
Thus the width in λ around the finite-rarity center is of order $\rho\sqrt\eta$. The center has expansion $1+c_*\rho+c_* K\rho^2+o(\rho^2)$. Use (2) when higher accuracy is needed. The expansion compares the leading center displacement with the width, even if the exact level set is used instead of its expansion.

**Noncommutation.** At $c_\rho=c_*$, taking rarity to zero first and then η to zero gives success probability 1/2. If $K\ne0$ the opposite order gives 1 for $K>0$ and 0 for $K<0$. Jointly, when $\eta/\rho^2\to h\in(0,\infty)$ the answer is $\Phi(K/(\sigma\sqrt h))$. The step crossover at order $\rho^2$ concerns this particular centering and nonzero K. It is not a universal extra critical exponent. For G=2 with unstabilized sample SD, A=1,C=2,b=.25, $c_*=4,\ I_b=1/3,\ K=-8/3$. The full-field correction has the same order as the noise at steps of order $\rho^2$.

**Consequence that distinguishes the laws.** In this same numerical example, choose $\delta=4\rho/(1+4\rho)$ to balance the ideal two-color race at the drift level and let $a\eta=4\rho^2$. The full algorithm and the control omitting F,M updates have different limiting success probabilities, $\Phi(4/(3\sqrt2))$ and $1/2$. At the common finite budget of [Proofs §7](PROOFS.md) with $x=.25$, the two incidence limits are .756 and .401. This difference is invisible in the fixed-step outer limit at fixed c.

## Controlled change of geometry

The fixed-step result extends to the smooth two-parameter example in [Proofs §6](PROOFS.md). An accumulated correction $p\log(1+u)$, $0<p<1$, changes the critical width from $\rho$ to $\rho^{1/(1-p)}$ although the asymptotic slope is unchanged. This shows exactly where the affine window stops being universal. We do not extrapolate the inner Gaussian result to this example.
