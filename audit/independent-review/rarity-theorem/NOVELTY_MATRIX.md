# Novelty matrix

Classes: **A** already proved in substantially identical form · **B** immediate corollary or elementary specialization · **C** nontrivial extension · **D** distinct result with related ingredients · **E** unresolved because a source could not be read. Sources and locations are in [PRIOR_ART](PRIOR_ART.md). "Not found" means not found in the searches listed there.

| Claim | Class | Reason |
|---|:---:|---|
| Deterministic inverse-square law | **B** | Li et al. Lemma 5 gives the t^(−1/2) suppression, Lemma 7 the 1/π return time. One integration combines them (derivation 1). |
| General exponent 1/(1−λ) | **B** | Solovev §4 gives the decay t^(−λ_eff). Lin et al. Assumption 3 is λ<1. One integration (derivation 2). The rarity exponent itself was not found stated. |
| Matching stochastic upper and lower bounds | **C** | Uniform bounds in ρ and η were not found. The tools (drift, supermartingale, stopping) are standard. |
| Fixed-step result at κ=0 | **C** | Prior fixed-step results are qualitative (Mei et al. 2502.07141 Thm 2; Lin et al. Thm 11) or concern t→∞ (Solovev). None found gives a rarity scale. |
| Positive-KL crossover | **D** | No precedent found. Huang et al. Thm 2.1 shows suppression persisting under weak KL, but gives no crossover in ρ. |
| Limiting constants and crossover function | **D** | Not found. Specific to three actions and this advantage rule. |
| Discovery versus establishment | **B/C** | The distinction is known; the shrinking-step example is an elementary corollary of the bounds. |
| n+1 law for several competitors (this review; also `generality/`) | **B/C** | λ_eff is Solovev's coefficient, so the exponent is class B given that paper. The stochastic rarity proof would be C. |

**Residual risk (E).** Sun and Agrawal, both on Zenodo, could not be read. Solovev reports that Sun's Theorem 3.2 uses the same projected margin and that Agrawal treats tabular leave-one-out groups for any number of arms. Either could move a row above to A or B.

## Derivation 1: inverse square from Li et al.

1. Under a dominant competitor with independent logits, exp θ(a₁) falls at least as fast as t^(−1/2) (Lemma 5, Eq. 40).
2. Starting from winner probability ρ instead of a constant only shifts θ(a₁), so m≈ρt^(−1/2). A matching lower bound follows from f≈1/(cη t) and conservation of the logit sum.
3. Growth needs ∫m dt≈1, the inverse-policy time used after Lemma 7 (Eqs. 46–47). So ρt^(1/2)≈1 and t≈ρ^(−2).

Assumptions used: exact gradient, tabular softmax, one dominant competitor, fixed gaps. These are the deterministic, tabular case of our theorem. Li et al. do not state a ρ-law.

## Derivation 2: 1/(1−λ) from Solovev

1. Take the incumbent H as leader and the losing actions as rivals N, with M the omitted action. Solovev's "outside velocity" formula says M's log-odds against H fall at (mᵀc_N) times the common rate of the rivals, where c_N=M_N⁻¹1. That coefficient is λ_eff. With one rival it is B/A.
2. The common rate integrates to log t (his Theorem 3 argument), so the odds of M are ρt^(−λ_eff+o(1)). His example has λ_eff=1.2 and "O_t = t^(−1.2+o(1))".
3. If λ_eff<1, ∫ρt^(−λ_eff)dt reaches order one at t=ρ^(−1/(1−λ_eff)+o(1)). If λ_eff>1 the integral converges, which is his permanent-loss case.

For independent logits with two rivals his quantities are B₁₂=1/2 and ‖Y‖²=3/2, so λ_eff=1−1/3=2/3 and the exponent is 3.

What this does not give: uniform constants, a proof that the o(1) is harmless up to the hit, any KL statement, or the sharp constants. Those are the theorem's remaining contribution.
