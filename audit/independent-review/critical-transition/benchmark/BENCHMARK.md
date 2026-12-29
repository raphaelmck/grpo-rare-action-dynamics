# Reviewer's benchmark, frozen before reading the target

Written 2026-12-28 by the reviewer (Claude). At this point no file in
`research/grpo-timing-theory/critical-transition/` had been opened. I had seen only its
file names and sizes, and the review brief, which discloses that (a) the claimed new
effect comes from mixed groups near the joint rarity and learning-rate transition, and
(b) the forecasts .7334 and .4013. I had derived the items below before that brief,
except where marked.

Status: hand derivation. The formula for S was checked by Monte Carlo of S itself
(`predictions.txt`). It was not checked against the training process.

Setting: x=log(f/h), y=log(m/h); H(u)=lambda u; lambda=1+c rho; a1 = U-step of a lone F;
theta = step in log(m/f) of a lone M; s0=b a1; S=s0*sum_j exp(-theta j) E_j, E_j iid Exp(1).

1. rho log(1+T) => X=-log(1-cS)/c (X=S at c=0); X=+infinity on {cS>=1}, c>0.
2. P(establish) -> P(S<1/c), c>0; 1 for c<=0.
3. P(M ever drawn) -> 1-exp(-1/(c s0)): drawing and establishing separate.
4. rho((1+T)^(1-lambda)-1)/(1-lambda) => S (capped at 1/c for c>0) as lambda->1 at any rate.
5. eta->0 after rho->0: S concentrates at P=bA g1/((C-A) g2), with a Gaussian window of
   width ~sqrt(eta) about c*=1/P. Limits should fail to commute only at that threshold.
6. Guess, not derived: a second transition near eta ~ rho^2 (diffusive noise sqrt(eta)
   against an O(rho) shift of the threshold).
7. The window lambda-1 ~ rho is not universal: H(u)=lambda u+c' log(1+u), 0<c'<1, gives
   rho^(1/(1-c')).

What the benchmark did NOT contain: any coefficient for a finite-rho displacement of
the threshold, any statement about mixed groups, and any joint-limit theorem.
Item 6 is the only part that touches the now-central claim.
