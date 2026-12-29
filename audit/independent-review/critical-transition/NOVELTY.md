# Novelty audit

I read the sources marked † in primary text. No result below was cited from memory. Searches are listed at the end. This is
not priority clearance.

## Provenance

The target's Abraham, Sun and Agrawal PDFs match the MD5 checksums that Zenodo publishes for records 24706137, 25336781
and 25217284. A fresh download of Solovev has the same SHA-256. The cited theorem locations I checked are correct.

## Closest results

| Source | What it already has | What it lacks |
|---|---|---|
| **Almada Monter & Bakhtin** †, *Scaling limit for the diffusion exit problem in the Levinson case*, SPA 121 (2011) 24–37, [arXiv:1006.2766v1](https://arxiv.org/abs/1006.2766v1), **Theorem 1** | The joint-limit rule. Noise ε, a drift perturbation ε^{α₁}Ψ and an initial displacement ε^{α₂}ξ together. The smallest exponent wins and ties add. | Diffusions, transversal exit, fixed coefficients. No jump chain, no corner. |
| **Almada Monter & Bakhtin** †, *Normal forms approach to diffusion near hyperbolic equilibria*, [arXiv:1006.3000v1](https://arxiv.org/abs/1006.3000v1), **Theorem 1** | Joint limit of the exit *direction* (a sign) and the exit *time* when starting ε^α from a separatrix. The template for (4). | Hyperbolic saddle, unperturbed drift. |
| **Menshikov & Shcherbakov** †, *Balls-in-bins models with asymmetric feedback and reflection*, ALEA 20 (2023), [arXiv:2204.05724v1](https://arxiv.org/abs/2204.05724v1), **Theorems 2.2–2.3** | An explicit separating curve for asymmetric competition. A displacement x^δ from it gives ½, Φ(ρ), or 0/1 as δ is below, equal to or above the fluctuation exponent. | Independent colors, so the embedding is exact. Displacement is imposed and not caused by the dynamics. |
| **Kingman** †, *Martingales in the OK Corral*, Bull. LMS 31 (1999) 601–606, [doi](https://doi.org/10.1112/S0024609399006098), **Theorem 3** | One normal variable whose sign gives the winner and whose size gives the margin. The same structure as (4). | A different chain. |
| **Mitzenmacher, Oliveira & Spencer** †, *A scaling result for explosive processes*, EJC 11 (2004), [doi](https://doi.org/10.37236/1784), **Theorem 1** | Monopoly probability Φ(λ)+O(a^{−1/2}) near balance. | Symmetric feedback. |
| **Abraham** †, [Zenodo 24706137](https://zenodo.org/records/24706137), **Prop. 6(iii) / 25(iii)**, Conj. 16, Remark 26 | See below. | See below. |
| **Sun** †, [Zenodo 25336781](https://zenodo.org/records/25336781), **Prop. F.6** "Noncommuting group and time limits" | A noncommutation result for GRPO. **Missing from the target's PRIOR_ART.** | Group size against time, not ρ against η. |

## Abraham, Proposition 6

- **(iii) gives the control arm exactly.** For G=2 with two correct answers and one wrong answer, the winner has the law of
  a race between two geometric exponential sums. As the step vanishes the probability tends to Φ, uniformly in the
  offset. With the target's mapping this is the FM-suppressed chain.
- **It does not give the full algorithm.** His exactness needs both correct answers to be equally rewarded. Every
  effective group then holds one correct and one wrong draw, and two independent colors result. In our model an F,M
  pair moves both coordinates, so the race is not an exact urn.
- **Conjecture 16** covers every G by the same route the target uses: a martingale limit around the mean-field path. It
  has a proof sketch, but it is a conjecture. The target proves a related statement, for a different model, where the
  limit variance turns out simple.
- **Remark 26** says, on numerical evidence, that with several wrong answers the threshold depends on the fluid path and
  not only on the leading constants. This is the qualitative content of "the full field moves the center".

So Abraham has the race and the Gaussian window, and anticipates the direction. He does not have the coefficient, the
joint limit, or the first-hit clock.

## Does a known theorem imply ours?

**Not literally, but the headline follows quickly.** In suitable coordinates the limit is a constant-velocity path aimed
at a corner. Mixed groups displace it by O(ρ) and noise by O(√η). Theorem 1 of 1006.2766 then gives the three regimes
once the early layer is treated as an initial displacement. Carrying this over to the jump chain and the corner takes about
a page ([SHORT_DERIVATION](SHORT_DERIVATION.md)). Not covered: uniform centering when η≪ρ².

## Claim ledger

| Claim | Class |
|---|---|
| Gaussian selection near the boundary | Known (Abraham; Mitzenmacher et al.; Menshikov–Shcherbakov) |
| Joint law of outcome and time or margin | Known form (Kingman; Almada Monter–Bakhtin) |
| Joint (ρ,η) regimes and noncommutation | Known mechanism, new instance |
| Fixed-step law with true failure probability | Short extension of known tools |
| Coefficient I_b for grouped policy gradients | **Not found elsewhere.** Elementary once posed |
| Exact center valid at all relative rates | **Not found elsewhere.** Careful, model-specific, standard method |

"A nonuniform stochastic approximation" is therefore an accurate description but not a novelty claim.

## Searches

Eleven web searches returned results, on: exit near separatrices; density-dependent chains near basin boundaries;
stochastic competition near the critical line; strongly reinforced and asymmetric urns; constant-step stochastic
approximation near saddles; nonuniform diffusion approximations; the OK Corral problem; joint step-size and
initialization limits for SGD; and 2026 softmax policy gradient work. One further search, on critical-threshold
corrections in population and epidemic models, was refused by the search tool and **was not completed**. That literature
remains unchecked. Ethier & Kurtz, chapter 11, and the Knessl–Matkowsky–Schuss–Tier work on boundary layers in jump
processes surfaced but were not read; both are natural places for a still closer theorem.
