# How suppression sets the time to learn a rare action

28 December 2026 · [Proofs](PROOFS.md) · [Boundaries](BOUNDARIES.md) · [CPU tests](VALIDATION.md) · [Prospective design](NEURAL_TEST.md) · [Assessment](ASSESSMENT.md)

[proof] denotes a derivation here unless marked existing. [num] denotes numerical evidence. There is no priority claim. All times are in learning-rate units. Let the initial probability of the winner tend to zero while the initial probability of a penalized alternative stays fixed.

**Main result.** Track how far training has pushed down a competing action in log odds, stripping out winner reinforcement. Call this displacement u. If it has cost the winner H(u) in log odds, the quantity controlling emergence is
$$
 F(z)=\int_0^z \exp(w-H(w))\,dw,\qquad
 \rho F(\log(1+t)).
$$
The exponential inside this integral is the improvement of winner odds **relative to the competitor**, before direct reinforcement. The proof compares two random accumulated updates at their own conditional rates. At zero KL the following conclusions hold even at fixed sufficiently small step.

| Suppression H | Typical time to a fixed positive probability |
|---|---|
| $\lambda u$, $0\le\lambda<1$ | $\Theta_P(\rho^{-1/(1-\lambda)})$ |
| $u$ | $\log(1+T)=\Theta_P(1/\rho)$ |
| $u+c\log(1+u)$, $0<c<1$ | $\log(1+T)=\Theta_P(\rho^{-1/(1-c)})$ |
| $u+\log(1+u)$ | $\log(1+\log(1+T))=\Theta_P(1/\rho)$ |
| $\lambda u$, $\lambda>1$, or preceding logarithmic correction with $c>1$ | probability of ever hitting tends to zero |

Here $\Theta_P$ means tight and bounded away from zero in probability. Failure at the bottom of the table refers to fixed-step **or** vanishing-step families under the stated assumptions. Discovery and establishment can behave differently.

## 1. Stochastic clock theorem [proof]

Let $x=\log(f/h), y=\log(m/h)$ denote current log odds for competitor and winner against incumbent, initially $(h,f,m)=(1-b-\rho,b,\rho)$ with fixed $0<b<1$. Use post-update first hit of a fixed $m\ge p_*\in(0,1)$, denoting its learning-rate time by T, infinite on failure. Work up to that hit. The theorem needs the following effective conditions on adapted coordinates $U,V$ starting at zero. They are sufficient conditions, not claimed necessary.

1. For a fixed nondecreasing Lipschitz H on the real line with H(0)=0,
$$
 x=x_0-U+R,\qquad y=y_0-H(U)+W .
$$
For each fixed L, on $U,V\ge-L$ require $|R|+|W|\le K_L$ when $V\le1$, and $\min(W,W-R)\ge dV-K_L$ everywhere for some $d>0$. These conditions apply also at the exit for the early exclusion of a hit, or one may assume bounded changes of x,y and apply them before the step. More generally the early bound may use any fixed positive V cutoff.
2. With conditional expectation given the past, jumps of U,V are bounded by $K\eta$ and
$$
 E\Delta U\asymp\eta f(1-f),\qquad E\Delta V\asymp\eta m,\qquad
 E(\Delta U)^2\le K\eta^2 f(1-f),\qquad E(\Delta V)^2\le K\eta^2 m .
$$
All constants are uniform in rarity, time and step. No independence of increments or gradient coordinates is required. With nonnegative increments the second moments follow automatically. For signed increments use sufficiently small $\eta$ independent of rarity. For nonnegative increments any fixed bounded step range works for first hitting.

For budgets $t=N\eta$ the conclusions are
$$
 \rho F(\log(1+t))\to0\ \Longrightarrow\ \Pr(T\le t)\to0,\qquad
 \rho F(\log(1+t))\to\infty\ \Longrightarrow\ \Pr(T>t)\to0.
$$
If $F(\infty)<\infty$ the first statement holds even at infinite budget. For diverging F the result equivalently gives $\rho F(\log(1+T))=\Theta_P(1)$. A fixed number of consecutive confirmations has the same asymptotics if the bounds extend to a slightly higher threshold and log probabilities have sufficiently small uniformly bounded steps. For a linear profile below one, nonnegative increments give bounded moments of **every fixed order** of $\rho^{1/(1-\lambda)} T$. The signed case as stated only gives probability bounds.

Two useful relaxations follow from the proof. With nonnegative increments the early comparison needs both U bounds but only the upper V rate. The late comparison needs only the upper U and lower V rates. Signed increments also need control of lower excursions, supplied here by both lower rates. One can use a lower suppression envelope for the early bound and an upper envelope for the late bound, including bounded additive errors. Thus if the cumulative cost is $\lambda u+o(u)$ uniformly in the required bounds, $\lambda<1$, then
$$
 \frac{\log(1+T)}{\log(1/\rho)}\ \longrightarrow_P\ \frac{1}{1-\lambda}.
$$
Convergence of a local slope alone need not give a pure power equivalent. At slope one even the qualitative outcome can depend on subleading terms.

## 2. What the update rule must supply [proof]

For affine logits, let the Gram of the gradients of x,y in a fixed positive metric be $(A,B;B,C)$ with $A,C>0$, $0\le B<C$ and $AC>B^2$. If the sampled ascent direction is $g_F\nabla x+g_M\nabla y$ before preconditioning, use
$$
 \Delta U=-A\eta g_F,\quad \Delta V=C\eta g_M,\quad
 H(u)=(B/A)u,\quad R=(B/C)V,\quad W=V .
$$
In particular **B need not be smaller than A**. Positive definiteness permits all three regimes. Assume fixed deterministic rewards $r_F<r_H<r_M$ and fresh on-policy samples. The following update rules satisfy §1.

* Ordinary one-draw REINFORCE with any predictable uniformly bounded action-independent baseline. Using $r_H$ gives nonnegative U,V. Other baselines may give signed increments. Independent batch averages preserve the bounds.
* Centered group rewards, with or without sample standardization, with detached coefficients and one update at the sampling policy. Any fixed group size at least two works, including division by the sample SD with zero assigned to constant groups. Arbitrary varying sizes at least two also work with a **fixed positive** SD stabilizer or without standardization. The constants need not be useful for very small stabilizers. The statement concerns updates, not a constant number of draws per update.
* Predictable scalar gains bounded above and away from zero and suitably bounded changing preconditioners described in [Boundaries](BOUNDARIES.md). Only the effective log odds and conditional moments enter. Softmax is one way to realize them. Reward gaps and normalizations affect constants through conditional drifts.

## 3. Sharp stochastic limits [proof]

In §1 with exact $R=rV,\ W=V,\ 0\le r<1$, put $d=1-r$. Suppose the conditional rates $E\Delta U/(\eta f),E\Delta V/(\eta m)$ converge uniformly to $\alpha,\beta>0$ as $f,m\to0$ and $H'(u)\to\lambda\in[0,1]$ at infinity, with F divergent. Assume $\eta\to0$ and the same bounds throughout. Write $a_0=1-b$, $P=b\alpha/(\beta d)$ and $u_\rho=F^{-1}(1/\rho)$. Then

* If $\lambda<1$ and $g=1/(1-\lambda)$,
$$
 \frac{T}{e^{u_\rho}}\ \longrightarrow_P\
 \frac{a_0}{\beta(1-\lambda)}\int_0^\infty
 [P(1-e^{-dv})]^{g-1}e^{-v}\,dv .
$$
For $\lambda=0$ interpret the power as one. For linear H and nonnegative increments convergence holds also in every finite positive moment.
* If $\lambda=1$, then $\rho F(\log(1+T))\to_P P$. For $H(u)=u$ this determines the leading logarithm. Exponentiating it does not yield a multiplicative equivalent for T.
* At fixed step ordinary centered sampled groups of any fixed size at least two in the affine model have a nondegenerate limit law for $\rho\log(1+T)$ at $\lambda=1$, with **infinite expected T** at small rarity. Even for $\lambda<1$ concentration at a finite rescaled constant fails for these updates. See [Proofs §4](PROOFS.md). More precisely, for $B=A<C$, let $a_1$ be the U jump on a lone F among incumbents and $a_2$ the V jump on a lone M. Including all mixed groups in the actual algorithm gives
$$
 \rho\log(1+T)\ \Rightarrow\ b a_1\sum_{j=0}^\infty e^{-j(1-B/C)a_2}E_j,
 \qquad E_j\ {\rm iid\ Exp}(1).
$$
The limit has positive finite variance. Neither the finite mean of this limit nor almost sure first hitting makes the ordinary hitting time integrable.

[proof, existing] For linear H below one this recovers [THEORY §4](../THEORY.md) at zero penalty, after absorbing A and C into the rates. The older sampled k3 result there and in [ANCHOR](../ANCHOR.md) supplies a crossover at $\kappa\asymp\rho^{1/(1-\lambda)}$ with matching initial reference and its own step assumptions. There is no general positive-KL assertion in the clock theorem.

## 4. More than one loser [proof]

For k fixed penalized actions with a common reward below H, one superior M, fixed positive starting loser probabilities with sum below one, use the same zero-penalty centered group update. Let the positive-definite contrast Gram be
$$
 \begin{pmatrix}A&B\\B^\top&C\end{pmatrix}.
$$
Here A is k by k. Let w uniquely minimize $z^\top Az/2-\mathbf1^\top z$ on $z\ge0$. Put $\lambda=B^\top w,\ Q=B^\top A^{-1}B$. Suppose $0\le\lambda<1$ and
$$
 C-Q>\sqrt Q\max\{\sqrt Q,\max_i\sqrt{A_{ii}-2B_i+Q}\}.
$$
Then $\log(1+T)/\log(1/\rho)\to_P1/(1-\lambda)$ at fixed bounded or vanishing step. This sufficient residual condition is conservative. [Proofs §5](PROOFS.md) also gives the early exponent bound without it. In particular **independent logits with k inferior alternatives have exponent k+1**. The formula allows unequal couplings and inactive constraints. It does not cover arbitrary distinct rewards among losers. For a fixed distribution over identical tied prompts with the same comparison kernel the reduction is exact. More general interference requires additional structure.

**Recommended centerpiece.** The integral criterion, the independent-logit k+1 consequence, and the change at slope one. Fixed-metric GRPO is an application. The other results delimit the claim.
