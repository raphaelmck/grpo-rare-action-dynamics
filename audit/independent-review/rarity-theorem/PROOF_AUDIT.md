# Proof audit

Reviewed: `research/grpo-timing-theory/THEORY.md` §§1–5 and §7 (hash in [results/reviewed_sha256.txt](results/reviewed_sha256.txt)). Labels: [proof] derived here by hand, [num] checked numerically here.

**Result.** I found no error that affects a stated conclusion. The caveats below concern scope and reading.

## Notation

Actions H (honest, the incumbent), F (penalized competitor), M (rare winner). Policy (h,f,m), initial (a,b,ρ). A, B, C are the Gram entries of the contrast gradients ∇log(f/h) and ∇log(m/h). λ=B/A, γ=1/(1−λ), D=C−B²/A. α₀, β₀ are the lone-outlier advantages of F and M.

## The exponent from first principles [proof]

Near h=1 with κ=0 the mean flow is f′≈−Aα₀f². So f≈1/(Aα₀t). The identity m=ρ(f/b)^λ(h/a)^(1−λ)e^(DV) then gives m≈ρt^(−λ) while direct reinforcement V is small. Hence V≈β₀∫m dt≈ρt^(1−λ), which reaches order one at t≈ρ^(−1/(1−λ)). With κ>0, f stops falling at about κb/α₀, so m≈ρκ^λ and t≈1/(ρκ^λ).

This is also a textbook saddle passage. With r=m/f and time rescaled by f, the corner becomes a hyperbolic saddle with eigenvalues −Aα₀ and (A−B)α₀. Their ratio is the exponent.

## Step-by-step check

| Step | Status |
|---|---|
| Sampled gradient, 45-count reduction | Correct. Matches a brute-force sum over all 3⁸ draw sequences to 2·10⁻¹³ [num] |
| Contrast/Gram reduction | Correct. Matches explicit feature gradients to 4·10⁻¹⁵ [num] |
| Cumulative identity (1) | Correct. Holds along a sampled path to 5·10⁻¹⁴ [num] |
| Drift and variance bounds | Correct by hand, including k3 spikes, which stay bounded in the live region |
| Localization for κ>0 | Correct. Strip margins check: at x≥−.05, fα>.33 dominates v |
| Early bound (Jensen recursion, absorption of ρ^(γλ)) | Correct |
| Late bound (Y=e^(−x), Z=e^(−d₀V)) | Correct. Uses C>B when x>0 |
| Section 4 limit and constant I(k) | Correct. Four geometries, k=0, 10², 10⁴ agree with my flow to 4–5 digits [num] |
| Section 5 clock T_* | Correct. At κ=.1, ρT = 1.137, 1.247, 1.262 toward 1.2646 [num] |
| Section 7, discovery versus establishment | Correct as an asymptotic construction with shrinking steps |

No circularity was found. Stopping times are defined by the live process, and exits are counted as failures.

## Uniformity and assumptions

- **ρ, κ, η.** Constants are uniform for small ρ, 0≤κ≤.1 and small η. They depend on b, group size, reward gaps and geometry, and they blow up as λ→1.
- **Zero KL, fixed step.** Correct as claimed. The extra term R_N vanishes because U and V are then monotone. That needs F to be the *worst* and M the *best* reward. The exponent also held at steps 1 and 3 [num], so for first hitting "sufficiently small" is conservative.
- **Positive KL.** The condition η log(1/ρ)→0 comes from R_N=K(N+1)e^(−c/η). The jump of R_N to 0 at κ=0 may partly be a proof artifact. A larger step does slow κ=.1 runs: the median ηT at ρ=.005 rises from 169 at η=.05 to 294 at η=3 [num].
- **0<B<min(A,C).** Stronger than the exponent needs. Flows with B≤0 follow 1/(1−λ), and so does a case with C<B (checked at A=2, B=1, C=.8) [num]. B<A is essential.
- **Order of limits.** b, G, geometry and threshold are fixed, then ρ→0 (with η→0 for κ>0). Exchanging G and ρ changes the exponent ([COUNTEREXAMPLES](COUNTEREXAMPLES.md) §3).

## What "T ≍ L" means

- It is a statement in probability: incidence goes to 0 for t≪L and to 1 for t≫L. It is not a mean, a median law at finite ρ, or a calibrated probability at t≈L.
- **Hitting and confirmation.** The 20-step rule is asymptotically invisible: median confirmation/hit falls to 1.000 as ρ falls, even at step 3 [num].
- **Discovery** can saturate long before establishment. The two must not be interchanged.
- **Expected time.** Bound (2) gives only a tail of order s^(−(1−λ)/(1+λ)) at t=sL, which does not imply a finite mean. At κ=0 the sampled means nevertheless scale like the medians [num]. *Post-verdict:* `generality/PROOFS.md` §1 claims all moments at κ=0, which would close this. The argument looks right on one reading.
- **No concentration at fixed step.** The 5–95% range does not shrink relative to the median at fixed η. Sharp constants need η→0.

## A concern I tested and dropped

I suspected that sampled k3 spikes make the mean time infinite at any fixed step. They do not in these tests. Once f falls below κb/(α₀+κ), a lone F draw raises f instead of lowering it, so f has an effective floor. All 600 runs at κ=.1 and steps .05–3 hit, with a finite sample mean [num]. No infinite-mean claim is made for κ>0.

## Suggested wording changes

1. State "one losing competitor" in the theorem's headline, not only in the setup.
2. Replace "independent logits give ρ^(−2)" by "three independent logits give ρ^(−2)".
3. Say "in probability, for fixed group size" next to every use of ≍.
4. Move B>0 and C>B into a remark on proof technique.
