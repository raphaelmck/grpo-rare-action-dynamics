# Unresolved questions

Ordered roughly by how much the answer would change the project.

1. **Recall floor in networks.** Theorem F and Corollary G1 make the
   equilibrium outcome depend on the lowest detection probability that
   representation change can reach on harmful outputs *while preserving
   whatever else the representation must do*. What determines this floor
   for a frozen linear probe on a normalized, multi-task representation? A
   natural link is to the "visible/invisible subspace" geometry of
   monitorability (Batra et al., as summarized in the report): the floor
   should be governed by how much of the harm-producing computation can be
   moved into directions orthogonal to the probe at fixed behaviour. No
   theorem yet.
2. **Anchored convergence for softmax policies (G2).** Prove that
   KL-regularized softmax policy gradient converges to the Gibbs policy at
   $d_T$ when the monitor scores converge (an asymptotically autonomous
   extension of known fixed-reward results), and quantify the relaxation
   time versus the evasion time. *(December 7: for Atlas's loss the target is
   the standardized-group fixed point of `atlas-kl-equilibrium.md`. That update
   is not a gradient field, and the uniqueness of its fixed point is open. In
   the testbed, Atlas-style runs at KL ≤ 0.01 whose probe was evaded (direct
   detector gradient) had not reached their instantaneous equilibrium after
   24,000 steps. With the world fixed, the sampling path changed their
   outcome. Without evasion they stayed near equilibrium. A multistart check
   found no second fixed point in 72 random problems. December 11: for exact
   gradients, and for stochastic updates with decreasing step sizes,
   convergence when the rewards converge follows from the theory of
   asymptotically autonomous systems and from Benaïm (1999). Constant step
   sizes, a detector driven by the policy's own samples, and rates remain
   open; see `../../literature/README.md`.)*
3. **Does the ex-ante advantage of the reduced flow survive realism?**
   Stochastic gradients, false positives (penalty on $F$, not $T$), larger
   models, and a learned baseline that predicts $H_T$ from initial gradient
   statistics. Better closures are available: relaxation toward the Gibbs
   point for KL runs, and a model for the growth of $k_{rr}$ during feature
   learning (the report's $K(s)$ idea, which is what the frozen-Gram closure
   misses).
4. **Strong coupling with constant audits (H5).** Prove that for $\gamma>1$
   constant audits fail (harm → 1) in the product model; numerically clear.
5. **Small-amplitude audit decay (H6).** Prove the critical exponent
   $1-\gamma$ and characterize the basin boundary in the amplitude–exponent
   plane.
6. **Adam.** Why the initial conductance ratio is 10–100× smaller under Adam
   than under GD in the same network, and whether a sign-descent version of
   Theorem D gives usable predictions. The per-term attribution under Adam
   is ill-conditioned (huge cancelling components).
7. **Detached gradients.** Here the theory reduces to gradient alignment.
   Recall still collapsed in many detached runs (via shared-parameter drift
   and selection among harmful outputs). A mechanism for this indirect route
   is missing.
8. **Prompt-level bistability.** Aggregate residual harm was a mixture of
   prompts locked into fully harmful or fully safe behaviour. A per-event
   version of the reduction, and a prediction of the locked-in fraction, are
   open.
9. **Refitted monitors.** If the probe is periodically refit, $d_T$ is not
   fixed and the anchored equilibrium becomes a two-player game. Does the
   memoryless conclusion persist?
10. **Priority.** No systematic literature search was done in this session
    for statements equivalent to Theorems D, F, G or the anchoring
    conclusion in the RLHF, reward-hacking or obfuscation literature. This
    must precede any novelty claim. *(December 7: two antecedents turned up
    for the Atlas-loss note. Vojnović and Yun (2025) give the k3 gradient
    and the standardized-group stationary equation, and Tang and Munos (2025)
    give the k3 stationary policy; see `atlas-kl-equilibrium.md`. December 11:
    a verified literature search now exists in `../../literature/README.md`.
    Its status table lists which results here are known, partially
    anticipated, or without antecedent.)*
