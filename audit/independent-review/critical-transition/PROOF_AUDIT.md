# Proof audit

I re-derived every displayed inequality by hand and checked constants numerically with separate code. This is a careful
reading, not a machine-checked proof.

## Result by item

| Item | Finding |
|---|---|
| Theorem 1, eq. (1), fixed-step law | **Holds.** Matches my frozen benchmark. The failure probability is proved separately from convergence of times, as it must be. |
| Ever drawing the winner, 1−exp[−1/(c b aη)] | **Holds.** Matches the benchmark. |
| Identity ρe^{−δU}f = b mZ and (5), (6) | **Hold.** |
| Separating curve (2) | **Holds.** The contraction is sound: the deviation of R is integrable, so the Lipschitz constant is O(ρ). Numerically, the coupling where l(0)=1 agrees with the true threshold of the forward mean flow to a relative 3·10⁻⁶ or better in six cases, including G=8. |
| K and the expansion | **Holds.** The remainder divided by ρ² stays bounded in four models. |
| (7) transverse drift | **Holds** in all three regions of Z/l. For small Z/l it avoids dividing by a vanishing rate, which is the step I most expected to fail. |
| (8) occupation bound | **Holds.** It is O(ρL²)+O(Le^{−kL}), L=log(1/ρ), with constants independent of η. |
| Terminal sign | **Holds.** On a hit Z/l ≤ Kρ^d, so D\*<0. With no hit U→∞ and D\*=Z\*≥0. Ties fall on the failure side. |
| (3) Gaussian law | **Holds.** Variance d₀v/2 confirmed. |
| (10) time conversion | **Holds, uniformly in η.** The band sum uses only monotone V with bounded jumps. The factor lost is polynomial in 1/ρ, the gain is exponential in 1/ρ. |
| (4) joint law | **Holds.** |
| No restriction on relative rates | **Holds** inside the window δ/ρ→c\*, η→0. |
| Noncommutation | **Holds as stated**, but see "K is not invariant". |

## Where I tried to break it

- **Exponentially small steps.** Every bound is a sum of ηm-weighted terms, controlled through the monotone V.
  The number of updates never enters. Tested to s₁=.01ρ² (about 27 million effective events per path): observed .0061
  against .0080. First-order centering predicts .4013 there.
- **Hits with F still large, or with H exhausted.** Both cases are covered by "either h or f is bounded below".
- **Failure with Z\*=0.** It would give D\*=0, which the criterion counts as failure. Consistent.
- **Larger groups, other rewards.** The target simulated its inner law only at G=2. At G=8 it holds with the predicted
  sign in all three coefficient cases.

No counterexample found.

## K is not invariant

At c=c\* the theorem says the sign of K decides the opposite order of limits. But c is defined through δ=λ−1. Measure
the excess by any other function that agrees to first order, and K changes by a multiple of c\*. For the target's own
example (G=2, b=.25, A=1, C=2), holding excess/ρ at 4:

| Excess measured as | (l(0)−1)/ρ as ρ→0 | Success probability, η→0 first |
|---|---:|---:|
| λ−1 | −2.67 | 0 |
| 1−1/λ | −6.67 | 0 |
| (λ³−1)/3 | **+1.33** | **1** |

The theorem is correct for its stated coordinate, and the text does say the crossover "concerns this particular
centering". It should not be a headline. The comparison with the matched two-color race is unaffected: its
displacement is c\*I_b·ρ=1.333ρ in all three coordinates.

## Where the coefficient vanishes

K = c\*I_b − Av/(Cba). Only the first term comes from mixed groups. The second is already in the two-color race,
through d=1−(A/C)(1+δ).

**K=0.** For G=2 with SD scaling, K=(C−A)/(A(1−b))−1/b, which is zero exactly when **C/A=1/b**. One case is b=½, C=2A.
The next order, about −3.9ρ² there, then decides, and the crossover moves to η~ρ⁴.

**c\*I_b=0.** I_b depends on G and on the gap ratio g=(R_M−R_H)/(R_H−R_F). With SD scaling:

| G | b=.068 | b=.25 | b=.6 |
|---:|---|---|---|
| 2 | always positive | always positive | always positive |
| 3 | positive on the range scanned | positive on the range scanned | positive on the range scanned |
| 4 | zero at g=.309 | zero at g=.229 | positive on the range scanned |
| 8 | zero at g=.683 | zero at g=.579 | zero at g=.268 |
| 16 | zero at g=.831 | zero at g=.712 | zero at g=.384 |

Below the zero, mixed groups **hurt** the winner. The project's rewards have g=.176, so at G=8 the sign is opposite to
the G=2 showcase. The reason: with an F in the group, the sample SD is large and M's scaled advantage shrinks. With raw
centering I_b is always positive, since R/R₀=(1+f/g)/(1−f) on m=0.

At the project's constants (G=8, b=.06807, A=2, C=3), K=−15.84. Of this, −14.68 is the two-color term and only
**−1.16** is mixed groups.

## "Negligible" groups are not negligible in the joint limit

Mixed groups are negligible at a fixed step because the expected number of winner–competitor groups before takeoff is O(ρ). At η~ρ² that number is
of order ρ/η, so it diverges. The holdout averaged 35.5 F,M groups per path. Their relative weight is O(ρ), the same
order as the noise. The result is a comparison of two small quantities, not an effect of vanishing events.

## Changes a referee would require

1. Expand the vanishing-step paragraph of §2 (finite total clock, and "discarding an arbitrarily short initial
   interval") into lemmas.
2. Expand the martingale CLT for an infinite random horizon.
3. Lead with c\*I_b, and state the coordinate dependence of K.
4. Define the control for G>2. It is given only for G=2.
5. State that the fixed-step law at realistic ρ should use the actual d, not d₀ (see REPLICATION, E4).
