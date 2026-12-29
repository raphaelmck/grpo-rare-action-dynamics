# Initial verdict (frozen)

Recorded 28 December 2026, 13:51 CET, by Claude (Opus 5.6), before opening `research/grpo-timing-theory/generality/` and without contact with the theory thread. File hashes of what was reviewed: [results/reviewed_sha256.txt](results/reviewed_sha256.txt). This file is not edited after this point. Later information goes in the other documents, marked as such.

**Correctness.** The theorem is correct as stated, as far as a line-by-line hand check and independent CPU code can show. I found no fatal gap.

**Novelty.** The explicit rarity law was not found stated anywhere. Its exponent is nevertheless elementary, and its ingredients are published:

- deterministic inverse square: class B, from Li et al. 2102.11270v3 (Lemmas 5 and 7) plus one integration;
- exponent 1/(1−λ): class B. Solovev (21 December 2026 preprint) proves the sampled polynomial decay t^(−λ_eff) for several rivals and a general feature Gram matrix. One integration gives the exponent. The threshold λ<1 is Assumption 3 of Lin et al. 2505.03155v2 for three arms;
- matching stochastic bounds and the fixed-step result: class C, modest, standard tools;
- positive-KL crossover and sharp constants: class D, narrow;
- discovery versus establishment: class B/C.

**Generality.** "Inverse square for independent logits" is an artifact of having exactly one losing competitor. With n of them the tabular exponent is n+1 (my derivation and check). With a large normalized group the exponent halves before the asymptotic regime is reached.

**Significance.** Weak as a standalone paper. At accessible rarity the exponents are not visible, Adam does not show them, natural gradient removes them, and no neural test isolates the geometry from the initial probability.

**Decision.** Do not make the existing theorem the centerpiece of a standalone paper. Keep it as short supporting theory in the reference-allocation paper. Invest further only in a generalized law, and only behind an early neural go/no-go test.
