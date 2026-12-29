# Independent review: the critical transition

2026-12-29. Reviewer: Claude. Target: `research/grpo-timing-theory/critical-transition/`, unchanged by this review
(hashes in `results/target_sha256.txt`).

## Verdict

| Question | Answer |
|---|---|
| Are the theorems correct? | **Yes, as far as I can determine.** No error found in either theorem, in (7)–(10), or in the noncommutation argument. Two passages are too compressed for a referee. |
| Does the frozen ρ=.01 holdout pass? | **Yes.** Full .7385, control .4143, difference .324. |
| Does that holdout test the exact center against its first-order form? | **No.** Both forecasts lie inside the ±.05 band. A larger exploratory run does separate them, in favour of the exact center. |
| Is the joint-limit phenomenon new? | **No.** "A small deterministic displacement competes with small noise, and the larger wins" is a general exit theorem from 2010, and has close analogues in urn models. |
| Is this exact theorem in the literature? | I did not find it. The new part is the coefficient, and a centering that stays valid at any relative rate. |

## The three findings that matter most

1. **The headline effect does not need the main machinery.** The order-one gap and the noncommutation follow in about a
   page from a first-order drift sum and a martingale CLT ([SHORT_DERIVATION](SHORT_DERIVATION.md)). The separating curve
   is needed only when the step is much smaller than ρ² *and* the coupling is tuned to within o(ρ) of critical.
2. **The coefficient K is the wrong headline.** Its sign depends on how "excess slope" is measured, so "the opposite
   order of limits gives 0" becomes "gives 1" under an equivalent parametrization. It also bundles in a term that has
   nothing to do with mixed groups. The meaningful quantity is c\*I_b, which can be positive, zero or negative.
3. **At the project's own constants the mixed-group effect is about one percentage point.** The showcase (G=2, b=.25)
   makes it large. At G=8, b=.068, A=2, C=3, step 1, the big finite-ρ errors come from using the limiting coupling in
   place of the actual one.

One point in the target's favour: astronomical horizons are not intrinsic. At ρ=.1 the gap is .575 against .334 after
only 2,600 groups.

## Files

- [PROOF_AUDIT](PROOF_AUDIT.md): what I checked, attempted counterexamples, where K vanishes.
- [SHORT_DERIVATION](SHORT_DERIVATION.md): how far standard tools go.
- [NOVELTY](NOVELTY.md): closest theorems, with exact locations.
- [REPLICATION](REPLICATION.md) and [PROTOCOL](PROTOCOL.md): the holdout and exploratory checks.
- `benchmark/`: my derivation, frozen before I opened the target. `checks/`, `results/`: code and raw output.

## Independence

I froze my benchmark first, but it was not blind to the brief, which already named the mixed-group effect and the two
forecasts. The benchmark agrees with the target's Theorem 1 and its separate formula for ever drawing the winner. It
contained no center displacement; it only guessed a transition near η~ρ². My simulators were written before I opened
the target's code.
