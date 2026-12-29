# 05 · Novelty matrix

**Method.**
1. I searched the workspace map first: `literature/README.md`, its report and `ADDENDA.md`.
2. I then ran targeted web searches on December 22, 2026 for:
   - stochastic softmax escape and rare-action policy gradient;
   - finite-group GRPO dynamics and regularization-dependent convergence;
   - reference choice and reference resets;
   - shared-gradient interference and likelihood displacement;
   - learning-dynamics decompositions;
   - optimizer-aware influence and data attribution.
3. Primary sources were read through arXiv HTML. Only verbatim-read locations are cited. Thirteen new entries were added to `literature/ADDENDA.md`, each with the limits of its verification.

**Labels.**
- *Implied*: follows from a published result.
- *Special case*.
- *Modest extension*: same technique, a new setting, or a sharper constant.
- *Materially distinct*: no published result found that gives it.

**Not finding a precedent is not proof of novelty.** The search covered indexed arXiv, proceedings and the map. It did not cover every venue or non-indexed workshop paper.

| Result | Closest published results (exact location) | Assessment |
|---|---|---|
| **Thm 1, stochastic rarity law** (time scale min{ρ^{−1/(1−λ)}, 1/(ρκ^λ)}) | • Mei et al., NeurIPS 2020: escape from a suboptimal corner takes t₀ = C/(Δ·π_{θ₁}(a\*)) (Thm 1; in the map).<br>• Mei et al. arXiv:2005.06392v3, Thm 2: rate 5/(c²t) for unregularized softmax PG, with c = inf π(a\*).<br>• Mei et al. arXiv:2110.15572v1, Thm 1 (in the map) and Thms 5–7: committal rate; softmax PG has κ = 1.<br>• Razin et al. arXiv:2310.20703v3, Thm 1: gradient ≤ 6·L·γ·STD^{2/3}.<br>• Huang et al. arXiv:2611.14467v1, abstract: exponentially many steps even with KL to the base model.<br>• Hochberg, SI Result 6/S3 (map): optimizer-dependent takeoff scaling. | **Materially distinct in statement; modest in technique.** Slow inverse-power escape of rare actions under softmax PG is well known: 1/c² rates and corner escape ∝ 1/π(a\*). No source found gives (i) the role of a *competitor's* geometry λ = aᵀb/‖a‖² in the exponent, or (ii) the crossover from ρ^{−γ} to 1/(ρκ^λ) under a sampled k3 penalty with fixed reference. The proof uses standard tools: stochastic approximation, exponential-supermartingale strips, killed-mean recursions. The result is a clean, correct special-model law. Its significance depends on whether the neural regime shares its exponents, which is untested. |
| **Thm 2, strict allocation ordering and elasticity bounds** | • Vojnović & Yun arXiv:2502.18548v3, Eqs. 10–11 (map): expected k3 gradient and binary stationarity.<br>• Huang et al. 2611.14467v1: the reference affects the convergence rate.<br>• Mroueh arXiv:2503.06639v4, Thm 2 (map): a recursion for the GRPO success probability in terms of p_ref. | **Materially distinct (no precedent found), modest in technique.** No source found compares *reference allocations among wrong answers* for the time to learn a rewarded error. The scalar ODE comparison and barrier arguments are standard. Mroueh's p_ref-dependent fixed point is about a different quantity (the stationary success probability) and a different regime. |
| **Thm 3, shared competitor** (cooperative two-prompt system) | • Kamke–Müller / Hirsch comparison for quasi-monotone ODEs (textbook technique; no specific citation verified here).<br>• Schaul et al. arXiv:1904.11455v1 §2 (ray interference: on-policy plateaus from interference).<br>• Razin et al. arXiv:2410.08847v4, App. D.1 Thm 4 (displacement through ⟨W_{y+}, W_{y−}⟩).<br>• Mei & Osband arXiv:2605.11908v1, Thm 6 (map; a shared-parameter counterexample for escape). | **Modest extension.** Applying monotone-system comparison to a two-prompt GRPO limit is new as far as I found. It holds only under λ ≤ ½, a common a and K ≥ 0, which the neural states violate. Ray interference and likelihood displacement are qualitative precedents for shared-geometry coupling between responses and prompts (displacement shows the opposite sign is possible). |
| **Prop 4, exposure reversal** | Exact time rescaling (η → dη). SimHack arXiv:2610.28707v1, abstract: "the initial hacking rate alone does not determine onset" (empirical, LLM RL). | **Implied by elementary time change.** Not a contribution beyond a remark. SimHack gives an empirical counterpart that the related-work section should cite. |
| **Effective-reinforcement identity** E_tΔL = I_t + B_t; affine form ηWℓᵀPb | • Ren & Sutherland arXiv:2407.10490v4, §2 Prop. 1, Eq. (3): Δlog π = −ηAKG + O(η²).<br>• TracIn arXiv:2002.08484v3, §3.2 and Eq. (1).<br>• LESS arXiv:2402.04333v3, §3.1 and Def. 3.1 (Adam update Γ = m/√(v+ε)). | **Measurement definition.** Add-and-subtract, plus a first-order influence form that is known (Ren & Sutherland's one-step decomposition; TracIn's per-step first-order influence). Not a mathematical contribution. |
| **Realized pathwise decomposition** L_600 − L_0 = ΣX + ΣZ and martingale unbiasedness | • In-Run Data Shapley arXiv:2406.11011v3, §3 Eq. (1) and §4.1 Thms 3–4: per-iteration local utilities summed over the realized run.<br>• Hara et al. arXiv:1906.08473v1, Defs. 2–3 and Eq. (2): counterfactual SGD propagated through later steps. | **Partially anticipated.** Realized-run additive accounting is prior art. Using GRPO's own random groups as the forking events, and the martingale argument for E ΣI, are small extensions. Hara et al.'s propagated deletion is exactly the estimand the one-step design does *not* target, and it is the natural repair (see `02`). |
| **AdamW attribution split** (fixed, current-denominator, momentum, residual) | LESS Def. 3.1 credits the whole Adam update, momentum included, to the current example. TracIn §3.2: the formula "should be changed appropriately" for Adam. In-Run Data Shapley: SGD-type update applied to AdamW runs (App. E.1). | **Modest.** An explicit one-step split under AdamW is a reasonable bookkeeping device. Prior art shows the conventions differ (LESS vs. one-step), and the manuscript should acknowledge them. |
| **Continuation-value identity; sustained-deletion nonidentification** | Performance-difference-type telescoping (standard technique). | **Elementary but useful as a caution.** Not novel mathematics. |
| **Binary stationary root, relaxation constant, weak-product limit** | Vojnović & Yun Eq. 11 + Singh et al. arXiv:2611.13560v1, App. L.1, Prop. 4, Eq. 6 (map); Davis & Recht arXiv:2510.13651v1 (map). | **Special case / modest extension.** The paper cites these correctly. |
| **Empirical phenomenon** (stronger sampled KL preserving and accelerating a rare rewarded error; discovery ≠ establishment) | • Garg 2026, Figs. 2–3 (map): first deceptive sample vs. takeoff.<br>• Atlas, Sec. 5.1 / App. J (map): stronger KL generally favored honesty.<br>• SimHack 2610.28707v1: onset is not determined by the initial rate.<br>• He, Fried & Welleck arXiv:2506.02355v2 §3.5: GRPO rarely lifts the rarest correct samples. | **The specific direction** (a stronger KL penalty *accelerating* establishment of a grader error by preserving it during competitor suppression) **has no precedent I found.** It is the paper's most distinctive contribution. It is shown on one selected task with replication of exposure but not of timing on a second. |

## Required related-work additions

- **SimHack** (empirical onset of reward hacking; initial rate does not determine onset).
- **Huang et al. 2026** (reference choice and convergence time; reference resets). This bears directly on the planned reference switch.
- **Ren & Sutherland** and **Razin et al. 2025** (one-step cross-response dynamics; displacement through shared geometry).
- **TracIn**, **In-Run Data Shapley**, **Hara et al.** and **LESS** for the measurement design. Explain how the one-step AdamW deletion differs from Adam-aware (LESS) and propagated (Hara) influence.
- **Schaul et al.** (ray interference) for the shared-gradient section.
- **Mei et al. 2020/2021** escape and committal results: already mapped, but not cited in the manuscript, which cites only Mei et al. 2023 and Mei & Osband 2026. They are the most direct precedents for the inverse-square regime.

## Novelty verdict

The **theory** is a set of correct, scoped results in a stylized three-logit model. Thms 1–2 are distinct as stated, but they rely on standard techniques and lack a quantitative empirical bridge. Thm 3 is a constrained extension, and Prop. 4 is a remark. The **measurement framework** is mostly prior art in new clothing, plus one structural bias under AdamW that the paper does not state. The **empirical phenomenon** is the novel element, but its generality rests on a single passing task.
