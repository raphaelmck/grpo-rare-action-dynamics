# How much follows from standard tools?

Reviewer's derivation, 2026-12-29. [proof] unless marked. Notation is the target's. Purpose: to test whether the
headline effect needs the separating curve. It does not. Nothing here is proposed as a new result.

## 1. The limit problem is a straight line aimed at a corner

Use the coordinates $\zeta=e^{-\delta U}$ and $Z=e^{-dV}$, both starting at 1, and the clock $\theta=\sum\eta mZ$.
The exact identity $\rho\zeta f=b\,mZ$ gives, per unit of $\theta$ and up to $O(\eta)$,
$$\zeta' = -(\delta/\rho)\,b\,\alpha(f,m),\qquad Z'=-d\,\beta(f,m).$$
Away from the two ends of the path $f,m\to0$, so the velocity is the constant $-(c\,b\alpha_0,\ d_0\beta_0)$.
Success means that $Z$ reaches zero first; failure means that $\zeta$ does. At $c=c_*$ the line from $(1,1)$ hits the
corner. The noise is of order $\sqrt\eta$. Mixed groups matter only while $U=O(1)$, that is in a layer
$1-\zeta=O(\rho)$, where the velocity is off by $O(1)$. They therefore displace the path by $O(\rho)$.

So the joint transition is the comparison of an $O(\rho)$ displacement with an $O(\sqrt\eta)$ fluctuation.

## 2. The closest general theorem

Almada Monter & Bakhtin, *Scaling limit for the diffusion exit problem in the Levinson case*, arXiv:1006.2766v1,
Theorem 1. For $dX=(b+\epsilon^{\alpha_1}\Psi_\epsilon)dt+\epsilon\sigma dW$ with $X(0)=x_0+\epsilon^{\alpha_2}\xi_\epsilon$
and a transversal exit surface, the exit time and place, centered at the deterministic values and divided by
$\epsilon^{\alpha}$, $\alpha=\alpha_1\wedge\alpha_2\wedge1$, converge to the sum of those three contributions
(initial, drift, Gaussian) whose exponent equals $\alpha$.

Put $\epsilon=\sqrt\eta$ and treat the layer as an initial displacement of size $\rho$. The theorem's rule
"the smallest exponent wins, ties add" is then exactly the target's three cases $\eta\gg\rho^2$, $\eta\asymp\rho^2$,
$\eta\ll\rho^2$ at leading order.

It does not literally apply. The process is a jump chain and not a diffusion, the layer has order-one drift error, and
the exit is decided inside a $\sqrt\eta$ neighbourhood of a corner where both rates degenerate. Section 3 closes
these gaps for this model.

## 3. A one-page proof of the joint law, without the separating curve

**Claim.** Let $\delta/\rho=c_\rho\to c_*$, $\eta\to0$, $\rho=O(\sqrt\eta)$. If
$(c_*/c_\rho-1+\rho K)/(\sigma\sqrt\eta)\to z$, then $\Pr(T<\infty)\to\Phi(z)$.

Let $\kappa=d\rho R_0/(b\delta)=c_*/c_\rho-\rho Av/(Cba)+o(\rho)$ and $\hat D=Z-\kappa e^{-\delta U}$. Taylor expansion
and the identity $\rho e^{-\delta U}f=b\,mZ$ give
$$E\Delta\hat D=-\eta\,d\,mZ\,q(f,m)+O(\eta^2mZ),\qquad q=\beta-R_0\alpha,\quad q(0,0)=0.$$

*Drift.* By the identity again, $\sum\eta dmZq=(d\rho/b)\sum\eta e^{-\delta U}fq$.
- Up to a fixed level $U=A$ we have $EV\le K\rho A$, so the policy is $(f_b(U),0)+o_P(1)$. Since
  $E\Delta U=\eta f\alpha$, the sum converges to $\int_0^A(\beta/\alpha-R_0)\,du$ along $(f_b,0)$.
- Beyond $A$, while $V\le U/2$, both odds are at most $Ke^{-U/2}$, so the expected remainder is at most $Ke^{-A/2}$.
- With $L=\log(1/\rho)$, the chance that $V>U/2$ for some $U\in[A,K'L]$ is $O(\rho L)$, because $V\ge1$ is needed and
  $m/f\le K\rho$ before that.
- If $V>U/2$ first occurs at $U>K'L$ then $m/f\ge\rho^{-1}$ for $K'$ large. From there
  $\sum\eta f\le K\rho\sum\eta m e^{-d\Delta V}=O_P(\rho)$ until $U$ rises by one, which has probability $O(\rho)$.

Let $A\to\infty$. The total drift is $-(d_0\rho/b)(R_0I_b+o_P(1))=-\rho c_*I_b+o_P(\rho)$.

*Noise.* The target's variance computation applies unchanged: predictable variance $d_0v\eta/2$, jumps $O(\eta)$, so
the martingale part is $\sigma\sqrt\eta\,N+o_P(\sqrt\eta)$.

*Sign.* At a hit $Z/e^{-\delta U}\to0$, so $\hat D_*<0$. Without a hit $U\to\infty$ and $\hat D_*=Z_*\ge0$.

Hence success is the event $1-\kappa-\rho c_*I_b+\sigma\sqrt\eta N+o_P(\rho+\sqrt\eta)<0$. Because
$1-\kappa-\rho c_*I_b=1-c_*/c_\rho-\rho K+o(\rho)$, this is the claim. $\square$

The matched comparison is the same line without the $I_b$ term. So the order-one gap between the full algorithm and
the two-colour race at $\eta\asymp\rho^2$ follows from a first-order drift sum and a martingale CLT. The time law (4)
then follows from $\log T\approx\omega U_*$ as in the target's §5.

## 4. What is left for the target's own machinery

| Statement | Needs the separating curve and (7)–(9)? |
|---|---|
| Φ-law, order-one gap and noncommutation when $\eta\gtrsim\rho^2$ | No. Section 3. |
| Opposite order of limits at $K\ne0$ | No. A nonzero drift of order ρ dominates. |
| Φ-law for $\eta\ll\rho^2$ with the coupling tuned to within $o(\rho)$ of the center | **Yes.** $\hat D$ has an uncontrolled $o(\rho)$ error; $D=Z-l(U)$ has none. |
| No restriction on relative rates | **Yes**, for the same reason. |

The genuinely additional mathematics is therefore uniform centering: an exact deterministic level set that keeps the
Gaussian law valid when the noise is much smaller than every power of ρ in the expansion of the center.
That is a careful argument for one model. It is not a new method: comparing a chain with the invariant curve of its
mean flow, and bounding the drift of the difference by a multiple of the difference, is a standard device.
