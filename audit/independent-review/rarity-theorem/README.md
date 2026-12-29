# Independent review of the stochastic rarity theorem

28 December 2026 · Claude (Opus 5.6) · CPU only

**Verdict.** The theorem is correct in its model. It should not be the centerpiece of a standalone paper. The explicit rarity law was not found in print, but its exponent follows in a few lines from published results, and the model is too narrow to support the interpretation. Keep it as short supporting theory. Invest further only in a generalized law, behind an early neural go/no-go test.

| Question | Answer | Where |
|---|---|---|
| Is it correct? | Yes at the claimed scale. No fatal gap found. Constants reproduce to 4–5 digits, including at geometries the project did not test. | [PROOF_AUDIT](PROOF_AUDIT.md) |
| Is it known? | Not in this form. The deterministic law and the exponent 1/(1−λ) are elementary consequences of prior work (class B). The stochastic bounds, crossover and constants are new as far as searched, but modest. | [PRIOR_ART](PRIOR_ART.md), [NOVELTY_MATRIX](NOVELTY_MATRIX.md) |
| Is "inverse square for independent logits" general? | No. It holds for exactly one losing competitor. With n of them the exponent is n+1. | [COUNTEREXAMPLES](COUNTEREXAMPLES.md) |
| Does it matter in practice? | Not shown. The exponents are not visible at accessible rarity, and no neural test separates geometry from initial probability. | [SIGNIFICANCE](SIGNIFICANCE.md) |

## The three findings that decide it

1. **The closest prior work appeared a week ago.** [Solovev, 21 December 2026](https://sergeisoly.github.io/research/four-actions/four.pdf) analyzes sampled leave-one-out REINFORCE at a fixed step with a general feature Gram matrix. It proves that an undrawn best action's odds decay like t^(−λ_eff), with λ_eff the same projected coefficient that sets our exponent. One integration gives 1/(1−λ). For three arms, λ<1 is Assumption 3 of [Lin et al., 2505.03155v2](https://arxiv.org/abs/2505.03155v2). The project's literature map contains neither.
2. **The headline exponent depends on the number of competitors.** Two and three independent-logit competitors gave exponents 2.99 and 3.87 (still rising toward 4) in sampled runs. The theory thread reached the same n+1 law independently.
3. **Nothing yet links it to neural training.** Between ρ=.02 and .0025 the zero-penalty slope is 1.5–1.8, not 2, and the κ=.1 slope is 1.3–1.4, not 1. The project's own Adam controls show no stable exponent.

## Investment decision

| Paper | Priority |
|---|---|
| 1. Existing theorem alone | Do not pursue. Likely reject at ICML. |
| 2. Generalized law with neural validation | Conditional. Continue only if measured geometry predicts timing beyond initial probability on natural (unconstructed) gradients. |
| 3. Reference-allocation paper, theorem as support | Highest priority of the three. Keep the theorem in the supplement, where it already is. |

Details and the gate are in [SIGNIFICANCE](SIGNIFICANCE.md).

## Limits of this review

- The proof check is one reviewer's hand check plus numerics, not a formal verification.
- Two directly relevant December 2026 preprints, [Sun](https://zenodo.org/records/25336781) and [Agrawal](https://zenodo.org/records/25217284), could not be opened: Zenodo refused automated access. **Someone should read both before any novelty claim is made.**
- The initial verdict was [frozen](INITIAL_VERDICT.md) before `generality/` was opened. Anything that uses that directory is marked *post-verdict*. I did not audit its proofs in full.

[REPRODUCE](REPRODUCE.md) lists the commands and outputs.
