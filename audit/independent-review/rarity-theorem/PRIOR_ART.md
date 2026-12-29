# Prior art

All sources below were read in their primary text (PDF) on 28 December 2026 unless marked otherwise. Our setup: H incumbent, F competitor, M rare winner, λ=B/A.

## Closest antecedents

| Source | Location | What it proves | Relation to our theorem |
|---|---|---|---|
| **Solovev**, *Keeping the best of four actions in reach*, 21 Dec 2026. [PDF](https://sergeisoly.github.io/research/four-actions/four.pdf), self-hosted, not peer reviewed; the author says the proofs "have not yet had independent human review" | Thm 1; §4 (outside velocity formula; permanent omission); Thms 3–4 | Four actions, linear softmax, sampled leave-one-out groups, fixed step. An omitted best action's odds satisfy "O_t = t^(−1.2+o(1))" in the example; in general the power is the projected coefficient mᵀM_N⁻¹1. Permanent loss is possible iff it exceeds 1 (acute faces). At equality all moments of the time to a majority are infinite. | **Closest.** The coefficient is λ_eff. Gives the exponent after one integration. No rarity limit, no KL. |
| **Lin, Mei, et al.**, [2505.03155v2](https://arxiv.org/abs/2505.03155v2), 1 Oct 2026 | Assumption 3, Thm 4; Assumption 4, Thms 9–11 | Global convergence for K=3 if "⟨ϕ2 − ϕ3, ϕ1 − ϕ3⟩ > 0", with extensions to K arms, sampled updates and arbitrary constant steps | With 1=M, 2=H, 3=F the condition is A−B>0, **exactly λ<1**. No rate in the initial probability. |
| **Li, Wei, Chi, Gu, Chen**, [2102.11270v3](https://arxiv.org/abs/2102.11270v3) | Lemma 5, Eq. 40; Lemma 7, Eqs. 45–47 | Under a dominant competitor the optimal logit "keeps dropping at a rate of log O(1/√t)". Return time is "proportional to the inverse policy iterate". | The mechanism behind the inverse square. Exact gradient, uniform start. |
| **Mei et al.**, [2005.06392v3](https://arxiv.org/abs/2005.06392v3) | Lemma 6, Eq. 14; Thm 2 | For three arms, the optimal probability is lowest at the first time π(1)/π(3) crosses a constant | Same phase variable m/f. The constant c in the rate hides our ρ². |
| **Huang et al.**, [2611.14467v1](https://arxiv.org/abs/2611.14467v1) | Thm 2.1 (full version C.1) | Exact gradient, tabular, with or without KL: the optimal probability can fall to exp(−Θ(1/√ε)) before recovery | Suppression by a competitor under weak KL. The competitor also earns high reward; the parameter is the reward gap, not rarity. |
| **Mei et al.**, *Escaping the Gravitational Pull of Softmax*, NeurIPS 2020 | Thm 1 | Escape time at least C/(Δ·π(a*)) | The competitor-free exponent 1 |
| **Lin & Ie**, [2604.25907v4](https://arxiv.org/abs/2604.25907v4) | Thms 3.1–3.2 | Escape time Θ(p₀^(−(1−q))/(1−q)) with bounded score | Exponent 1 at q=0 without a competitor. A rarity power law with a tunable exponent, by a different mechanism. |
| **Mei & Osband**, [2605.11908v1](https://arxiv.org/abs/2605.11908v1) | Eqs. 4, 7; Thm 6 | Corner escape and a shared-parameter obstruction | Qualitative form of the mechanism |

## Related, not anticipating

- **Bruin**, [1908.05675v1](https://arxiv.org/abs/1908.05675v1), Thm 1.1: at a cubic neutral saddle, entry distance ξ(η,T)=ξ₀(η)T^(−β₂)(1+…). The same normal-form device in another degree. Shows the exponent is a standard passage computation.
- **Mei et al.**, [2502.07141v1](https://arxiv.org/abs/2502.07141v1), Thm 2: convergence at any constant step. Asymptotic only.
- **Lattimore**, [2603.10219v1](https://arxiv.org/abs/2603.10219v1), Thm 10: many bad arms, k≥C log(n/Δ₂), give linear regret. Remark 11's discussion doubts the bound for k=3. Supports competitor count as the important variable.
- **Moya, Thornley, Lin**, [2609.35677v2](https://arxiv.org/abs/2609.35677v2), Prop. 3.2: a gradient-geometry condition for growth of the hacked share. States that "how rare hacks emerge and become common remains open". Motivation, no timing law.
- **Hochberg**, [2611.37511v2](https://arxiv.org/abs/2611.37511v2), SI Result 6 and S3: takeoff time "roughly inversely proportional" to frequency, steeper under plain ascent and shallower under Adam. "These finite runs do not establish a scaling law".
- **SimHack**, [2610.28707v1](https://arxiv.org/abs/2610.28707v1): initial hacking rate alone does not determine onset (empirical).
- **Li, Pandey, Chen**, [2611.13218v1](https://arxiv.org/abs/2611.13218v1), Prop. 2: direction of drift from cross-prompt sharing.
- **Schaul et al.** [1904.11455v1](https://arxiv.org/abs/1904.11455v1); **Cesani et al.** [2603.15001v2](https://arxiv.org/abs/2603.15001v2); **Mroueh** [2503.06639v4](https://arxiv.org/abs/2503.06639v4); **Laroche & Tachet des Combes**, AISTATS 2022, Thm 6; **Rawal & DeWeese** [2605.01288v4](https://arxiv.org/abs/2605.01288v4), Thm 4.2; [2603.06957v2](https://arxiv.org/abs/2603.06957v2): related plateaus, barriers and escape laws. No rarity exponent set by gradient overlap.
- **Young & Wells**, [LessWrong, 14 July 2026](https://www.lesswrong.com/posts/72AAjXAxS7Pow9Fie/toy-models-of-initialisation-effects-on-rl-dynamics): the same three-action toy model with finite groups. Simulations and qualitative statements, no timing law. It asks how long a suboptimal behaviour can stay dominant as dimension grows, which the n+1 law addresses.
- **Prime Intellect**, [blog, May 2026](https://www.primeintellect.ai/blog/reward-hacking): in LLM runs, onset is roughly log-linear in baseline rate ("each 2× of baseline saves ~3-5 steps"). Does not look like power 1 or 2.

## Could not be read (class E)

| Source | What is known, second-hand |
|---|---|
| **Qian Sun**, *The Geometry of Feedback Extinction in On-Policy Learning*, [Zenodo 25336781](https://zenodo.org/records/25336781), 17 Dec 2026 | Abstract as shown by a search engine: extinction threshold Σw_i>1 for binary tasks under a shared linear policy. Solovev §8 says its Thm 3.2 margin equals his coefficient. |
| **Siddharth Agrawal**, *The Starvation Law for Softmax Stochastic Gradient Bandits*, [Zenodo 25217284](https://zenodo.org/records/25217284), Dec 2026 | Critical step size for logarithmic regret. Solovev says it treats tabular leave-one-out groups for any number of arms. |
| **Luke Abraham**, *Which Correct Answer Survives?*, Zenodo 24706137 | Known only from Solovev's citation |
| Klebaner et al. on boundary escape; Eigen–Schuster hyperbolic growth; Ben Arous et al.; Pezeshki et al. | Located through search, full text not read |

Zenodo returned 403 "restricted due to unusual traffic" to my requests. I did not try to bypass this.

## Searches that found no direct match

Run 28 December 2026 through a web search tool, not an exhaustive database search: inverse-square escape; ρ^(−(K−1)) or arm-count-dependent exponents; exact three-arm trajectories; invasion of a hyperbolically declining resident; branching with polynomially decaying rates; search phase of SGD with a competing feature; kernel-dependent learning-time exponents; 1/p versus 1/p² for rare correct answers; reward-hacking onset power laws; degenerate Lotka–Volterra passage times; gradient starvation exponents; geometry-dependent rates for log-linear policy gradient; rare best action with margin-dependent hitting time.

Not finding a match is weak evidence. The closest source was found through a LessWrong comment, and it is on no preprint server I searched.
