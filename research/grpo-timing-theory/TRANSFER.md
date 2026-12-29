# When the preserved error is a set of strings

27 December 2026 · [CPU evidence and forecasts](TRANSFER_RESULTS.md) · [Manuscript handoff](TRANSFER_HANDOFF.md)

**Scope.** Compare A (original reference) minus P (proportional reallocation) under the same neutral reward. Positive means that A preserves more accepted error M relative to the single correct string H on the chosen log scale. In the letter experiment M is one choice. In generated sorting M contains 219 strings. A policy can improve the *average log odds of those strings* relative to its competitor while losing on *log odds of their sum*. The size of this discrepancy is measurable exactly. Here the discrepancy is large enough to explain the sign of the mean even on the training pool.

## 1. What the local gradient predicts

[proof] Work with finite positive fixed-length policies, sampled on policy, one ascent step per group at likelihood ratio one. For a sequence $l$ on input $i$, let $F$ denote rejection and $b_i=p_0(F|i)$. A uses $p_0$. To form P multiply rejected leaves by .1, and all other leaves by $(1-.1b_i)/(1-b_i)$. Thus P increases the **absolute** target mass of M while preserving all accepted-string odds. Write $w(l)$ for this multiplier and $u(s)=E_0[w(l)\mid s,i]$. Then
$$
q_P(a\mid s)=p_0(a\mid s)\frac{u(sa)}{u(s)} .
$$
This follows by dividing the two prefix masses. It identifies exactly where reference allocation can act. Children with identical conditional acceptance probabilities give zero contrast at that node. Even along accepted paths, the intervening factors can differ although their products agree.

[lit] For sampled k3 with draws detached, the ascent contribution at a visited node is $\kappa(q(a|s)/p(a|s)-1)\nabla\log p(a|s)$ before averaging. Summing over the current token gives $\kappa J_s^\top(q_s-p_s)$, where $J_s$ is the logit Jacobian. See [Tang & Munos, 2506.09477v1, Eq. 3 and App. A](https://arxiv.org/abs/2506.09477v1) and [Vojnović & Yun, 2502.18548v3, Eq. 10](https://arxiv.org/abs/2502.18548v3). This uses the gradient of the penalty $\mathrm{KL}(q_s\Vert p_s)$ with negative sign at a fixed prefix.

[proof] The standardized reward term cancels at a common state under matched draws. The raw expected A−P direction at initialization is
$$
D_i=\frac{\kappa}{T}\sum_s p_0(s|i)J_{is}^\top(q_{A,is}-q_{P,is}).
$$
A full sequence k3 would instead weight the two reference scores by their own prefix reaches. For example, at initialization P's term would use $q_P(s|i)$ in place of $p_0(s|i)$. For the single letter this reduces to the [proportional control](../../audit/code/proportional-control/MECHANISM.md), $\kappa(.9b_i)(\nabla\log(F/H)-c_0\nabla\log(M/H))$ with $c_0=M_0/(M_0+H_0)$.

Write $y_j=\log(p_j(M)/p_j(H))$ and $L_j=\nabla y_j(0)$. For fixed positive semidefinite update metric B the first-order response is $K_{ji}=L_j^\top B D_i$. For weights on the inputs, the relevant average uses **all source–target pairs**. A positive diagonal places no sign constraint on this rectangular average. For the additive head $z_{is}=z^0_{is}+x_{is}W$ and $B=I$, each pair of nodes interacts through $x_{jt}x_{is}^\top$ times the inner product of their logit coefficients. A common direction can contribute at every target even without any target overlap. [lit] Related cross-input linearization appears in [Ren & Sutherland, 2407.10490v4, §2 Prop. 1 Eq. 3](https://arxiv.org/abs/2407.10490v4). See also [Razin et al., 2410.08847v4, App. D.1 Thm. 4 and D.2 Thm. 6](https://arxiv.org/abs/2410.08847v4) on displacement in DPO. No priority claim.

## 2. A finite sign criterion [proof]

Fix an input, suppress its index and use the common initial policy as baseline throughout. For either fitted policy $r=A,P$, let $\mu_r(l)=p_r(l\mid M)$, $d_r(l)=\log(p_r(l)/p_0(l))$, and
$$
G_r=\sum_{l\in M}\mu_0(l)[d_r(l)-d_r(H)],\qquad
J_r=\mathrm{KL}(\mu_0\Vert\mu_r).
$$
Then, writing $\Delta$ for A minus P,
$$
\boxed{\quad y_A-y_P=\Delta G+\Delta J.\quad}
$$
Indeed $\log(\mu_0(l)/\mu_r(l))=\log(p_r(M)/p_0(M))-d_r(l)$. Average this equality and subtract the H change. The same identity holds for any common weighted average of input and paired-run differences. Hence **if $\Delta G>0$, reversal occurs exactly when $J_P-J_A>\Delta G$**, with the same averaging convention. $J_r$ is the gap between the log of a weighted arithmetic mean of likelihood ratios and their weighted mean log. It measures redistribution relative to baseline, not entropy. It can grow via moving mass toward a few alternatives or away from them. This is an accounting identity at fixed endpoints, without a causal claim about what generated the weights.

To connect to the gradient, write $a_{rs}=z_{rs}-z^0_s$ for the actual logit displacement at node s and
$$
S_r(l)=\sum_{(s,t)\in l}(a_{rs,t}-p_{0s}^\top a_{rs}),\qquad
C_r(l)=\sum_{s\in l}\mathrm{KL}(p_{0s}\Vert p_{rs}).
$$
The softmax log normalizer gives $d_r(l)=S_r(l)-C_r(l)$ exactly, by subtracting the baseline expected logit change at each node. Thus
$$
G_r=\underbrace{E_{\mu_0} S_r(l)-S_r(H)}_{\text{linear in logit displacement}}
+\underbrace{C_r(H)-E_{\mu_0} C_r(l)}_{\text{prefix normalization}} .
$$
For the frozen head the first term is exactly $\langle L,W_r\rangle$. It evaluates **where training actually went** through the initial readout. Its sign need not agree with the startup gradient. For nonlinear models replace $a$ by the actual logit differences, or explicitly retain the residual $a-J(0)(\theta_r-\theta_0)$ inside the linear functional.

**Localizing the reversal.** Factor $\mu_r$ along the tree. Expanding the log of this product gives
$$
J_r=\sum_s \mu_0(s)\,\mathrm{KL}(\mu_0(\cdot|s)\Vert\mu_r(\cdot|s)).
$$
Omit zero-weight nodes. The root term $J_{r,1}$ uses the first digit **conditional on completing an M string**. With $M_a$ the subset beginning with digit a, subtracting $\Delta J_1$ from the endpoint gives exactly
$$
\sum_{a:\mu_0(M_a)>0}\mu_0(M_a)\Delta\log[p(M_a)/p(H)].
$$
This follows by applying the same identity to buckets. It is an alternate diagnostic with fixed weights. Subsequent tokens affect bucket probabilities too. A large root term does not identify which training depth caused it.

**Quantitative approximation.** Multiply the fitted residual logits by $c$ at inference. With $V_r(l)=\sum_{s\in l}\mathrm{Var}_{p_{0s}} a_{rs}$,
$$
y_r(c)-y_0=c(E_{\mu_0}S_r-S_r(H))+
\frac{c^2}{2}\big[V_r(H)-E_{\mu_0}V_r+\mathrm{Var}_{\mu_0}S_r\big]+O(c^3).
$$
The first two derivatives of the node log partition are its mean and variance. Differentiating $\log E_{\mu_0}\exp d_r(l;c)$ adds the between-string variance. The remainder is bounded by $|c|^3/6$ times the maximum absolute third derivative of $y_r$ on the segment, finite on this finite tree. This gives a computable approximation using initial probabilities and trained weights. It supplies no accuracy guarantee at full scale without a bound or check. The zero of the quadratic need not be the true crossover. A positive linear contrast and negative full contrast do guarantee at least one interior crossing by continuity.

## 3. Limits of transfer [proof except where indicated]

* **Single displayed letter.** With one H and one M at the same node, both $J$ and the prefix normalization contrast vanish identically. The response equals the change in their logit difference for any optimizer. The specific pooling reversal above is impossible there. Multiple paths with just one M can still have different prefix normalizers.
* **Shared LoRA.** In the historical readout (external record) rank-eight adapters act inside attention on Q and V. For a layer perturbation $BAh$, the differential includes $dB\,Ah+B\,dA\,h+BA\,dh$ up to the fixed multiplier. A zero B initially removes the direct $dA$ term. Downstream Jacobians and features can subsequently change. The relevant interaction is the full cross-node $J_{jt} B_{\rm metric} J_{is}^\top$. A rank constraint does not set its sign. The frozen projected head also shares parameters, but its logit Jacobian stays fixed. The two tasks change output support, architecture, reference construction and optimization together.
* **Adam.** At the first step the response involves $E[\phi(g_A)-\phi(g_P)]$, $\phi(g)=g/(|g|+\epsilon)$ coordinatewise, including the shared reward gradient inside each argument. At later steps use the difference of the two bias-corrected moment updates with each arm's own denominator. For the head, accumulating these actual steps against $L$ yields the exact linear term. Shared reward gradients need no longer match after divergence. A rotation $x\mapsto xR$ with orthogonal R preserves the raw kernel. If $W'=R^\top W$, matched draws produce $g'=R^\top g$, so scalar SGD preserves the logits inductively. Coordinatewise Adam generally violates this equality. For example a 45-degree rotation of a coordinate vector splits one nonzero entry into two, each normalized separately.
* **What to measure.** Compare the same-input and full source-to-panel kernel at a common checkpoint, then measure paired finite logit changes and the resulting $G,J$ on the same panel. For letter LoRA, directly compare the actual change of the M−H logit gap with its fixed-Jacobian prediction under the recorded parameter increments. This separates failure of initial gradient transfer from model nonlinearity. For generation additionally retain the conditional next-token distributions within M or sum completed strings by prefix. Track absolute M separately. An odds advantage can accompany a probability loss. A history difference in levels gives no sign for a subsequent history-by-bonus interaction in the factorial proposal (external record).
